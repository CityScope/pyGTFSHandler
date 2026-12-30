# -*- coding: utf-8 -*-
"""``BaseGTFSDownloader``, the interface of every downloader.

Subclasses implement ``search_feeds()`` returning ``GTFSFeedMetadata``; ``download_feeds()`` is shared and
accepts results of any downloader. The API key is resolved by ``downloaders.utils.config.get_api_key``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from .utils.config import get_api_key
from .utils.download import download_feeds
from .utils.models import GTFSFeedMetadata

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    from typing import Any


class BaseGTFSDownloader(ABC):
    """Abstract base class for a GTFS catalog/source downloader client.

    Subclasses must implement `search_feeds()`. `download_feeds()` is
    shared across all sources and downloads whatever `GTFSFeedMetadata`
    list is passed to it.

    Attributes:
        api_key: The API key used to authenticate with the source, or
            None if the source requires no authentication.
    """

    #: Name of the environment variable holding the API key for this
    #: source. Subclasses should override this (e.g. "NAP_API_KEY").
    API_KEY_ENV_VAR: str = ""

    #: Short identifier for this source, stored on every
    #: `GTFSFeedMetadata.source` this downloader produces.
    SOURCE_NAME: str = ""

    #: Set to True to download from servers with a broken certificate.
    allow_insecure: bool = False

    def __init__(self, api_key: Optional[str] = None) -> None:
        """Initialize the downloader with an API key.

        Args:
            api_key: API key for the source. If not provided, it is
                resolved via `downloaders.utils.config.get_api_key`: the
                `API_KEY_ENV_VAR` environment variable, then a local API
                keys file, if either is set up.
        """
        self.api_key = get_api_key(self.SOURCE_NAME, api_key, self.API_KEY_ENV_VAR)

    @abstractmethod
    def search_feeds(self, *args: Any, **kwargs: Any) -> List[GTFSFeedMetadata]:
        """Search the source's catalog for GTFS feeds.

        Returns:
            A list of `GTFSFeedMetadata` describing the matching feeds.

        Args:
            *args: Source-specific filters.
            **kwargs: Source-specific filters.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError

    def download_feeds(
        self,
        feeds: List[GTFSFeedMetadata],
        download_folder: str,
        overwrite: bool = False,
        unzip: bool = True,
    ) -> List[str]:
        """Download previously found feeds to a local folder.

        Args:
            feeds: Feeds to download, as returned by `search_feeds()`.
            download_folder: Directory to store (and, if `unzip`,
                extract) the downloaded feeds into.
            overwrite: If True, re-download and replace files that
                already exist on disk.
            unzip: If True, extract each ZIP after downloading and delete
                the ZIP file.

        Returns:
            Absolute paths to the downloaded feeds (ZIP files, or
            extracted folders if `unzip` is True).
        """
        return download_feeds(
            feeds, download_folder, overwrite=overwrite, unzip=unzip, allow_insecure=self.allow_insecure
        )
