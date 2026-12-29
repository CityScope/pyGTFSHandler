# -*- coding: utf-8 -*-
"""Client for the Mobility Database API (https://mobilitydatabase.org).

A refresh token gives short-lived bearer tokens, renewed automatically. ``search_feeds`` filters by
provider, producer URL, country, subdivision, municipality, official status and box. Several values of a
filter become one call per combination, merged by feed id; ``None`` in a list keeps feeds lacking that field
(a second, unfiltered pass); large limits are paginated by offset.
"""

import itertools
import logging
import os
import shutil
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import requests

from ..utils.stack_gtfs import historic_stack
from .base import BaseGTFSDownloader
from .utils.aoi import AOIType, bbox_from_aoi
from .utils.dates import DateLike, normalize_date_range
from .utils.historic import (
    cleanup_version_paths,
    download_and_stitch_versions,
    select_versions_covering_range,
    zip_stitched_feed,
)
from .utils.http import request_json
from .utils.models import GTFSFeedMetadata
from .utils.naming import sanitize_filename

logger = logging.getLogger(__name__)


class MobilityDatabaseDownloader(BaseGTFSDownloader):
    """Client for searching and downloading feeds from the Mobility Database.

    Authenticates via OAuth2 using a long-lived refresh token (obtained
    from the Mobility Database website), which is exchanged for short-lived
    access tokens as needed.
    """

    BASE_URL = "https://api.mobilitydatabase.org/v1"
    TOKEN_ENDPOINT = f"{BASE_URL}/tokens"
    GTFS_FEEDS_ENDPOINT = f"{BASE_URL}/gtfs_feeds"

    #: The Mobility Database uses a refresh token, not treated as a plain
    #: static API key; kept here only so `search_feeds` error messages and
    #: `BaseGTFSDownloader` stay consistent with other downloaders.
    API_KEY_ENV_VAR = "MOBILITY_DATABASE_REFRESH_TOKEN"
    SOURCE_NAME = "mobility_database"

    def __init__(self, api_key: Optional[str] = None) -> None:
        """Initialize the client and obtain an initial access token.

        Args:
            api_key: Long-lived refresh token obtained from the Mobility
                Database website. If not provided, it is read from the
                `MOBILITY_DATABASE_REFRESH_TOKEN` environment variable.

        Raises:
            ValueError: If no refresh token is available.
        """
        super().__init__(api_key=api_key)
        if not self.api_key:
            raise ValueError(
                "A refresh token is required (pass api_key or set "
                f"{self.API_KEY_ENV_VAR})."
            )

        self._access_token: Optional[str] = None
        self._token_expires_at: Optional[datetime] = None
        self._ensure_access_token()

    # -------------------------------------------------------------------
    # Authentication
    # -------------------------------------------------------------------

    def _ensure_access_token(self) -> None:
        """Obtain or refresh the access token using the refresh token.

        Access tokens typically expire after one hour; this refreshes
        automatically whenever the cached token is missing or is within
        five minutes of expiry.

        Raises:
            ConnectionError: If the token request fails.
            ValueError: If the token response has no access token.
        """
        if (
            self._access_token
            and self._token_expires_at
            and datetime.now() < self._token_expires_at - timedelta(minutes=5)
        ):
            return

        logger.info("Obtaining or refreshing Mobility Database access token...")
        try:
            token_data = request_json(
                "POST",
                self.TOKEN_ENDPOINT,
                headers={"Content-Type": "application/json"},
                json={"refresh_token": self.api_key},
            )
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Failed to obtain access token: {e}") from e

        access_token = token_data.get("access_token")
        if not access_token:
            raise ValueError("Access token missing in token response.")

        self._access_token = access_token
        expires_in = token_data.get("expires_in", 3600)
        self._token_expires_at = datetime.now() + timedelta(seconds=expires_in)
        logger.info("Access token obtained successfully.")

    def _authorized_request(self, method: str, url: str, **kwargs) -> Any:
        """Perform an authorized request, refreshing the token if needed.

        Args:
            method: HTTP method (GET, POST, etc.).
            url: Target endpoint URL.
            **kwargs: Additional arguments forwarded to
                `downloaders.utils.http.request_json`.

        Returns:
            The decoded JSON response body.
        """
        self._ensure_access_token()
        headers = kwargs.pop("headers", {}) or {}
        headers["Authorization"] = f"Bearer {self._access_token}"
        return request_json(method, url, headers=headers, **kwargs)

    # -------------------------------------------------------------------
    # Parameter preparation
    # -------------------------------------------------------------------

    @staticmethod
    def _prepare_list_param(
        param_name: str, value: Optional[Union[str, List[Optional[str]]]]
    ) -> Tuple[Optional[List[str]], bool]:
        """Normalize a filter value into a list of strings plus a None-flag.

        Args:
            param_name: Parameter name, used only for error messages.
            value: A single string, a list of strings (optionally
                containing `None`), or `None`.

        Returns:
            A tuple `(values, include_none)` where `values` is the list
            of non-`None` string values (or `None` if there are none) and
            `include_none` indicates whether `None` was present in `value`.

        Raises:
            TypeError: If `value` (or one of its items) is not a string,
                `None`, or a list of those.
        """
        if value is None:
            return None, False
        if isinstance(value, str):
            return [value], False
        if isinstance(value, list):
            valid_items = []
            has_none = False
            for item in value:
                if item is None:
                    has_none = True
                elif isinstance(item, str):
                    valid_items.append(item)
                else:
                    raise TypeError(
                        f"All items in '{param_name}' must be strings or None; got {type(item)}"
                    )
            return valid_items or None, has_none
        raise TypeError(
            f"Expected string, list[str|None], or None for '{param_name}', got {type(value)}"
        )

    # -------------------------------------------------------------------
    # Search feeds
    # -------------------------------------------------------------------

    def _search_feeds_page(
        self,
        aoi: Optional[AOIType] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        provider: Optional[Union[str, List[Optional[str]]]] = None,
        producer_url: Optional[Union[str, List[Optional[str]]]] = None,
        country_code: Optional[Union[str, List[Optional[str]]]] = None,
        subdivision_name: Optional[Union[str, List[Optional[str]]]] = None,
        municipality: Optional[Union[str, List[Optional[str]]]] = None,
        bounding_filter_method: str = "partially_enclosed",
        is_official: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Perform a single (non-paginated) search request.

        Handles combining multi-value filters into per-request parameter
        combinations and merging/de-duplicating their results, including a
        second pass for filter values that requested `None` (missing
        field) matches.

        Returns:
            A list of raw feed dictionaries, as returned by the API.
        """
        param_requests = {
            "provider": self._prepare_list_param("provider", provider),
            "producer_url": self._prepare_list_param("producer_url", producer_url),
            "country_code": self._prepare_list_param("country_code", country_code),
            "subdivision_name": self._prepare_list_param("subdivision_name", subdivision_name),
            "municipality": self._prepare_list_param("municipality", municipality),
        }
        needs_none_pass = any(flag for _, flag in param_requests.values())

        base_params: Dict[str, Any] = {}
        if limit is not None:
            base_params["limit"] = str(limit)
        if offset is not None:
            if offset < 0:
                raise ValueError("Offset cannot be negative.")
            base_params["offset"] = str(offset)
        if is_official is not None:
            base_params["is_official"] = str(is_official).lower()

        if aoi is not None:
            min_lon, min_lat, max_lon, max_lat = bbox_from_aoi(aoi)
            base_params["dataset_latitudes"] = f"{min_lat},{max_lat}"
            base_params["dataset_longitudes"] = f"{min_lon},{max_lon}"

            valid_methods = ["completely_enclosed", "partially_enclosed", "disjoint"]
            if bounding_filter_method not in valid_methods:
                raise ValueError(f"Invalid bounding_filter_method: {bounding_filter_method}")
            base_params["bounding_filter_method"] = bounding_filter_method

        non_none_values = {k: v[0] for k, v in param_requests.items() if v[0]}
        keys, lists = zip(*non_none_values.items()) if non_none_values else ([], [])

        all_feed_ids = set()
        results: List[Dict[str, Any]] = []

        for combo in itertools.product(*lists):
            params = {**base_params, **dict(zip(keys, combo))}
            try:
                data = self._authorized_request("GET", self.GTFS_FEEDS_ENDPOINT, params=params)
            except requests.exceptions.RequestException as e:
                logger.warning(f"API request failed for params {params}: {e}")
                continue

            for feed in data:
                feed_id = feed.get("id")
                if feed_id and feed_id not in all_feed_ids:
                    results.append(feed)
                    all_feed_ids.add(feed_id)

        if needs_none_pass:
            omitted_values = {k: v[0] for k, v in param_requests.items() if v[0] and not v[1]}
            keys_o, lists_o = zip(*omitted_values.items()) if omitted_values else ([], [])

            for combo in itertools.product(*lists_o) if lists_o else [()]:
                params = {**base_params, **dict(zip(keys_o, combo))}
                try:
                    data = self._authorized_request("GET", self.GTFS_FEEDS_ENDPOINT, params=params)
                except requests.exceptions.RequestException as e:
                    logger.warning(f"API request failed for params {params}: {e}")
                    continue

                for feed in data:
                    feed_id = feed.get("id")
                    if not feed_id or feed_id in all_feed_ids:
                        continue

                    matches_none = True
                    for param_name, (_, include_none_flag) in param_requests.items():
                        if include_none_flag:
                            if param_name in ("provider", "producer_url"):
                                field_value = feed.get(param_name)
                            else:
                                locs = feed.get("locations")
                                field_value = locs[0].get(param_name) if locs else None
                            if field_value is not None:
                                matches_none = False
                                break

                    if matches_none:
                        results.append(feed)
                        all_feed_ids.add(feed_id)

        return results

    def search_feeds(
        self,
        aoi: Optional[AOIType] = None,
        limit: Optional[int] = 100_000,
        offset: Optional[int] = None,
        provider: Optional[Union[str, List[Optional[str]]]] = None,
        producer_url: Optional[Union[str, List[Optional[str]]]] = None,
        country_code: Optional[Union[str, List[Optional[str]]]] = None,
        subdivision_name: Optional[Union[str, List[Optional[str]]]] = None,
        municipality: Optional[Union[str, List[Optional[str]]]] = None,
        bounding_filter_method: str = "partially_enclosed",
        is_official: Optional[bool] = None,
    ) -> List[GTFSFeedMetadata]:
        """Search the Mobility Database for GTFS feeds.

        Text filters take a string or a list; None in the list also matches feeds without a value.

        Args:
            aoi: Area to search.
            limit: Maximum number of feeds; above 200 it pages.
            offset: Pagination offset.
            provider: Provider name filter.
            producer_url: Producer URL filter.
            country_code: Country code filter.
            subdivision_name: Subdivision filter.
            municipality: Municipality filter.
            bounding_filter_method: ``"completely_enclosed"``, ``"partially_enclosed"`` or ``"disjoint"``.
            is_official: Filter by official status.

        Returns:
            Feeds with a download URL.
        """
        MAX_PAGE = 200
        kwargs = dict(
            aoi=aoi,
            provider=provider,
            producer_url=producer_url,
            country_code=country_code,
            subdivision_name=subdivision_name,
            municipality=municipality,
            bounding_filter_method=bounding_filter_method,
            is_official=is_official,
        )

        if limit is None:
            limit = MAX_PAGE

        if limit <= MAX_PAGE:
            raw_feeds = self._search_feeds_page(limit=limit, offset=offset, **kwargs)
        else:
            raw_feeds = []
            used_ids = set()
            remaining = limit
            current_offset = offset if offset is not None else 0

            while remaining > 0:
                page_limit = min(MAX_PAGE, remaining)
                page_results = self._search_feeds_page(
                    limit=page_limit, offset=current_offset, **kwargs
                )
                if not page_results:
                    break

                for feed in page_results:
                    fid = feed.get("id")
                    if fid and fid not in used_ids:
                        raw_feeds.append(feed)
                        used_ids.add(fid)

                remaining -= page_limit
                current_offset += page_limit
                if len(page_results) < page_limit:
                    break

        return [
            feed
            for feed in (self._to_feed_metadata(raw) for raw in raw_feeds)
            if feed is not None
        ]

    def _to_feed_metadata(self, raw: Dict[str, Any]) -> Optional[GTFSFeedMetadata]:
        """Convert a raw Mobility Database feed dict to `GTFSFeedMetadata`.

        Args:
            raw: A single feed dictionary from the search API response.

        Returns:
            The corresponding `GTFSFeedMetadata`, or `None` if the feed
            has no usable download URL.
        """
        latest_dataset = raw.get("latest_dataset") or {}
        hosted_url = latest_dataset.get("hosted_url")
        if not hosted_url:
            logger.warning(f"Feed '{raw.get('id')}' has no 'latest_dataset.hosted_url'. Skipping.")
            return None

        locations = raw.get("locations") or []
        country_code = locations[0].get("country_code") if locations else None

        return GTFSFeedMetadata(
            id=str(raw.get("id", "")),
            download_url=hosted_url,
            name=raw.get("feed_name"),
            provider=raw.get("provider"),
            country_code=country_code,
            source=self.SOURCE_NAME,
            raw=raw,
        )

    # -------------------------------------------------------------------
    # Historic-version stitching
    # -------------------------------------------------------------------

    @staticmethod
    def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
        """Parse an ISO 8601 date-time string, dropping timezone info."""
        if not value:
            return None
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)

    @classmethod
    def _dataset_start(cls, dataset: Dict[str, Any]) -> Optional[datetime]:
        return cls._parse_iso_datetime(dataset.get("service_date_range_start"))

    @classmethod
    def _dataset_end(cls, dataset: Dict[str, Any]) -> Optional[datetime]:
        return cls._parse_iso_datetime(dataset.get("service_date_range_end"))

    def find_dataset_history(
        self,
        feed_id: str,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """List every published dataset (version) recorded for a feed.

        Uses `/v1/gtfs_feeds/{id}/datasets`, which -- unlike
        `search_feeds`'s `latest_dataset` -- returns the full publication
        history MobilityData has recorded for the feed, each already
        tagged with `service_date_range_start`/`service_date_range_end`:
        the real service period MobilityData computed from that dataset's
        own `calendar.txt`/`calendar_dates.txt`, not just when it was
        downloaded.

        Args:
            feed_id: Mobility Database feed id (e.g. `"mdb-10"`).
            limit: Maximum number of dataset versions to fetch.

        Returns:
            Raw dataset dictionaries, sorted oldest to newest by
            `service_date_range_start` (entries missing that field sort
            last, in API order).
        """
        datasets = self._authorized_request(
            "GET", f"{self.GTFS_FEEDS_ENDPOINT}/{feed_id}/datasets", params={"limit": limit}
        )
        datasets.sort(key=lambda d: self._dataset_start(d) or datetime.max)
        return datasets

    def _download_dataset_version(self, version: Dict[str, Any], dest_zip_path: str) -> bool:
        """Download a single dataset version's zip to `dest_zip_path`."""
        url = version.get("hosted_url")
        if not url:
            logger.warning(f"Dataset '{version.get('id')}' has no 'hosted_url'. Skipping.")
            return False
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()
        except requests.exceptions.RequestException as e:
            logger.warning(f"Error downloading dataset '{version.get('id')}': {e}")
            return False

        with open(dest_zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return True

    def download_historic_stack(
        self,
        output_path: str,
        feed_id: str,
        start_date: DateLike,
        end_date: DateLike,
        day_separation: int = 1,
        overwrite: bool = False,
        aoi: Optional[AOIType] = None,
    ) -> Optional[str]:
        """Download a feed's past versions and stack them into one GTFS zip.

        Args:
            output_path: Folder to build the feed in.
            feed_id: Mobility Database id, e.g. ``"mdb-10"``.
            start_date: First date (``"today"``, a date or a string).
            end_date: Last date.
            day_separation: Minimum days a version is taken to stay valid.
            overwrite: Rebuild even if the output zip exists.
            aoi: Area to restrict stops to.

        Returns:
            Path of the zip, or None if no version covers the range.
        """
        os.makedirs(output_path, exist_ok=True)
        start_date, end_date = normalize_date_range(start_date, end_date)
        main_name = sanitize_filename(str(feed_id))
        zip_source_name = f"{self.SOURCE_NAME}_{main_name}"

        final_zip = os.path.join(
            output_path,
            f"{zip_source_name}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.zip",
        )
        if not overwrite and os.path.isfile(final_zip):
            logger.info(f"'{final_zip}' already exists. Skipping.")
            return final_zip

        history = self.find_dataset_history(feed_id)
        versions = select_versions_covering_range(
            history, start_date, end_date, get_start=self._dataset_start
        )
        for version in versions:
            version["start_date"] = self._dataset_start(version)

        if not versions:
            logger.warning(f"No dataset versions found for feed '{feed_id}' in the requested range.")
            return None

        main_path = os.path.normpath(os.path.join(output_path, main_name))
        path_stack = download_and_stitch_versions(
            versions, main_path, day_separation, end_date, overwrite, self._download_dataset_version
        )
        if not path_stack:
            return None

        if os.path.isfile(path_stack[-1] + ".zip"):
            os.remove(path_stack[-1] + ".zip")

        historic_stack(path_stack, main_path, aoi)
        zip_path = zip_stitched_feed(main_path, zip_source_name, start_date, end_date, output_path)
        logger.info(f"Finished stitching historic dataset '{main_name}'.")

        cleanup_version_paths(path_stack)
        shutil.rmtree(main_path)

        return zip_path
