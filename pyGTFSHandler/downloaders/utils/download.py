# -*- coding: utf-8 -*-
"""Shared "download a list of feeds to disk" loop used by every downloader.

`search_feeds()` on any downloader returns a list of
`downloaders.utils.models.GTFSFeedMetadata`. Once a list of feeds has been
found, downloading them is the same operation regardless of which catalog
they came from: stream each `download_url` to a ZIP file inside
`download_folder`, skip or overwrite feeds that already exist on disk, and
optionally unzip the result. `download_feeds` implements that loop once so
`BaseGTFSDownloader.download_feeds` (and any downloader) can reuse it
instead of re-implementing the same file-handling logic.
"""

import logging
import os
import shutil
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

from ...utils import io
from .models import GTFSFeedMetadata
from .feed_bbox import write_feed_bbox
from .naming import build_feed_filename

logger = logging.getLogger(__name__)


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def _legacy_tls_session() -> requests.Session:
    """A session accepting weak/old TLS configurations (no certificate verification, cipher security level 0)."""
    import ssl

    from requests.adapters import HTTPAdapter

    class _Adapter(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            try:
                ctx.set_ciphers("DEFAULT@SECLEVEL=0")
            except ssl.SSLError:
                pass
            kwargs["ssl_context"] = ctx
            return super().init_poolmanager(*args, **kwargs)

    session = requests.Session()
    session.mount("https://", _Adapter())
    return session


def robust_get(url: str, timeout: int = 60, headers: Optional[Dict[str, str]] = None) -> requests.Response:
    """Streamed GET that survives the usual agency-site quirks.

    Sends a browser User-Agent (many transit sites answer 403/406 to the default
    python-requests one), retries connection resets, and, as a last resort for
    broken certificate chains, retries once without certificate verification.
    Raises `requests.RequestException` only after all of that failed. The caller
    must close/`with` the returned response.

    Args:
        url: URL to fetch.
        timeout: Timeout in seconds per attempt.
        headers: Extra request headers.

    Returns:
        The streamed response.

    Raises:
        requests.RequestException: When every attempt failed.
    """
    import time

    merged = {"User-Agent": BROWSER_USER_AGENT, **(headers or {})}
    last: Optional[Exception] = None
    verify = True
    session = requests
    for attempt in range(5):
        try:
            response = session.get(url, headers=merged, stream=True, timeout=timeout, allow_redirects=True, verify=verify)
            response.raise_for_status()
            return response
        except requests.exceptions.SSLError as exc:
            last = exc
            if verify:
                logger.warning(f"SSL verification failed for {url}; retrying without verification.")
                verify = False
            elif session is requests:
                # Old servers with weak TLS settings (e.g. NCTD): relax the cipher security level too.
                logger.warning(f"SSL handshake failed for {url}; retrying with legacy TLS settings.")
                session = _legacy_tls_session()
        except requests.exceptions.HTTPError as exc:
            last = exc
            if exc.response is not None and exc.response.status_code < 500:
                break  # 401/403/404...: retrying won't help
            time.sleep(2 * (attempt + 1))
        except requests.exceptions.RequestException as exc:  # resets, timeouts
            last = exc
            time.sleep(2 * (attempt + 1))
    assert last is not None
    raise last


def _unzip_downloads(unzip: bool, zip_paths: list[str]) -> list[str]:
    """Unzip the downloaded ZIPs if asked and save each feed's stop bbox."""
    if not unzip:
        for p in zip_paths:
            write_feed_bbox(p)   # the box of the stops is saved with every feed
        return zip_paths

    unzipped_count = 0
    result_paths = []
    for path in zip_paths:
        if path.endswith(".zip"):
            try:
                result_paths.append(io.unzip(path))
            except Exception as e:
                logger.error(f"Skipping unreadable feed '{path}': {e}")
                if os.path.exists(path):
                    os.remove(path)
                continue
            os.remove(path)
            unzipped_count += 1
        else:
            result_paths.append(path)

    if unzipped_count > 0:
        logger.info(f"Successfully unzipped {unzipped_count} feeds.")
    for p in result_paths:
        write_feed_bbox(p)   # the box of the stops is saved with every feed (also the ones that were already on disk)

    return result_paths


def download_feeds(
    feeds: List[GTFSFeedMetadata],
    download_folder: str,
    overwrite: bool = False,
    unzip: bool = True,
    request_timeout: int = 60,
    headers: Optional[Dict[str, str]] = None,
    max_workers: int = 6,
    per_host: int = 2,
) -> List[str]:
    """Download feeds as zips, in parallel but limited per server.

    Feeds already on disk are kept unless ``overwrite``; failed or refused ones are logged and skipped.

    Args:
        feeds: Feeds from a downloader's ``search_feeds``.
        download_folder: Destination folder.
        overwrite: Download again if present.
        unzip: Extract and delete the zips.
        request_timeout: Seconds per request.
        headers: Extra HTTP headers, e.g. for authentication.
        max_workers: Simultaneous downloads.
        per_host: Simultaneous downloads per server.

    Returns:
        Paths in the order of ``feeds``, skipped ones absent.
    """
    os.makedirs(download_folder, exist_ok=True)
    logged_overwrite = False
    logged_skip = False

    import threading
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlparse

    denied: List[str] = []
    host_slots: Dict[str, threading.Semaphore] = {}   # at most `per_host` downloads at once from one server: faster, never a burst
    slots_lock = threading.Lock()

    def _slot(url: str) -> threading.Semaphore:
        host = urlparse(url).netloc
        with slots_lock:
            return host_slots.setdefault(host, threading.Semaphore(per_host))

    def _one(feed: GTFSFeedMetadata) -> Optional[str]:
        """Download one feed (or find it already on disk); the path of its ZIP / folder, None when skipped or failed."""
        nonlocal logged_overwrite, logged_skip
        if not feed.download_url:
            logger.warning(f"Feed '{feed.id}' has no download URL. Skipping.")
            return None

        filename = build_feed_filename(feed.id, feed.name or "", feed.provider or "")
        if not filename:
            logger.warning(f"Skipping feed with no usable id/name/provider: {feed}")
            return None

        zip_path = os.path.join(download_folder, f"{filename}.zip")
        folder_path = os.path.join(download_folder, filename)

        if os.path.isfile(zip_path) or os.path.isdir(folder_path):
            if overwrite:
                if not logged_overwrite:
                    logger.info("Overwriting all existing feeds.")
                    logged_overwrite = True
                if os.path.isdir(folder_path):
                    shutil.rmtree(folder_path)
            else:
                if not logged_skip:
                    logger.info("Skipping all already downloaded feeds.")
                    logged_skip = True
                return os.path.abspath(folder_path if os.path.isdir(folder_path) else zip_path)

        with _slot(feed.download_url):
            try:
                with robust_get(feed.download_url, timeout=request_timeout, headers=headers) as r:
                    with open(zip_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 16):
                            f.write(chunk)
                return os.path.abspath(zip_path)
            except requests.exceptions.RequestException as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (401, 403):   # access refused (a login, a key or a licence is needed): reported once for all feeds below
                    denied.append(filename)
                else:
                    logger.error(f"Error downloading feed '{filename}': {e}")
                if os.path.exists(zip_path):
                    os.remove(zip_path)
                return None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(tqdm(pool.map(_one, feeds), total=len(feeds), desc="Downloading feeds"))   # pool.map keeps the order of `feeds`
    zip_paths: List[str] = [p for p in results if p]
    if denied:
        logger.warning(f"{len(denied)} feeds were not downloaded: the server refused access (HTTP 401/403: the file needs a login or key, or its licence "
                       f"does not allow copies; the same feed is often available from another source): {', '.join(sorted(denied)[:8])}"
                       + (" ..." if len(denied) > 8 else ""))

    logger.info(f"Successfully downloaded {len(zip_paths)} feeds.")

    return _unzip_downloads(unzip, zip_paths)
