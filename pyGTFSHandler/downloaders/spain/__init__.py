# -*- coding: utf-8 -*-
"""Downloaders for Spanish GTFS sources.

`operators` gives the operator, responsible authority and level (local, regional,
national, private) and route level of each feed and route. Currently holds `nap`, the client for Spain's National Access Point
(https://nap.transportes.gob.es), Spain's official catalog of public
transport datasets. Country-specific downloader packages (this one, and
any future ones) follow the same pattern: a `<country>/utils.py` module
for helpers specific to that country's source(s), and one module per
source implementing `downloaders.base.BaseGTFSDownloader`.
"""

from .nap import NAPDownloader
from .operators import describe_feed, describe_feeds, load_municipalities, load_provinces, load_rules, with_feed_route_level

__all__ = ["NAPDownloader", "describe_feed", "describe_feeds", "load_municipalities", "load_provinces", "load_rules", "with_feed_route_level"]
