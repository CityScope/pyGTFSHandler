# -*- coding: utf-8 -*-
"""Helpers not tied to one GTFS file.

- ``io``: find, unzip and read GTFS files.
- ``gtfs_checker``: parsing rules for single values (dates, times, route types, ids).
- ``geo_polars``: distances, grid cells and polars expression helpers.
- ``time_parsing``, ``date_parsing``: time strings, interpolation, epoch days, holidays.
- ``geocoding``: place or area to country and region.
- ``hashing``: content hash of a feed.
- ``colors``: route colours.
- ``processing_helpers``, ``plot_helpers``: post-processing, static plots, simple folium maps.
- ``stack_gtfs``: merge successive publications of one agency (``Feed`` treats each path as its own feed).
- ``stop_dates``: opening dates of stops from dated stations and roads.

The interactive ``route_map`` is in ``pyGTFSHandler.maps``.
"""
