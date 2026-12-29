# -*- coding: utf-8 -*-
"""Helpers shared by the downloaders; use them so retries, file names and areas behave the same.

- ``config``: API keys (argument, environment variable or local keys file).
- ``models``: ``GTFSFeedMetadata``, the result of every ``search_feeds()``.
- ``http``: ``request_json`` with timeout, error message and JSON decoding.
- ``aoi``: area of interest to ``(min_lon, min_lat, max_lon, max_lat)``.
- ``naming``: safe file names.
- ``download``: the download, unzip and skip/overwrite loop.
- ``fleet_frequency``: frequencies from a fleet, ``frequencies.txt``, line phases
  (``docs/methodology/new_area_gtfs_agent_guide.md``, section 8).
- ``coverage_check``: missing routes and frequencies (same guide, section 7).
"""

from . import aoi, config, download, http, naming
from .models import GTFSFeedMetadata

__all__ = ["aoi", "config", "download", "http", "naming", "GTFSFeedMetadata"]
