"""GTFS Feed Orchestration Module

This module provides the `Feed` class, which serves as the main entry point for
loading, integrating, and analyzing a complete General Transit Feed Specification (GTFS) dataset.
It orchestrates the loading and processing of individual GTFS files (`stops.txt`,
`trips.txt`, `routes.txt`, `calendar.txt`, `stop_times.txt`, `shapes.txt`, etc.)
by using dedicated model classes for each component.

What this file does:
-------------------
The `Feed` class acts as a high-level container that:
1.  **Loads Data**: Initializes and loads data from multiple GTFS files into
    specialized objects (`Stops`, `Trips`, `Routes`, `Calendar`, `StopTimes`, `Shapes`).
2.  **Applies Filters**: Allows for initial filtering of the entire feed based on
    various criteria such as an Area of Interest (AOI), date ranges, time ranges, specific `service_ids`,
    `trip_ids`, `stop_ids`, or `route_ids`.
3.  **Integrates Components**: Joins the data from all individual components into a
    single, unified Polars LazyFrame (`self.lf`). This master frame contains a
    denormalized view of the schedule, linking stops, times, trips, routes,
    and services.
4.  **Handles Data Inconsistencies**:
    -   It ensures that trips generated from `frequencies.txt` (especially those
        crossing midnight) are correctly added to the main trips table.
    -   It performs advanced, shape-based interpolation for stop times that
        could not be fixed with simple methods, using distance-traveled data to
        estimate arrival/departure times accurately.
    -   For all trips and stops that happen after midnight the service_id will have "_night"
        added starting in the first stop after midnight.
5.  **Provides Analysis Methods**: Offers high-level methods for common GTFS
    analyses, such as:
    -   Calculating service intensity (number of trips x stops) over a date range.
    -   Calculating the mean headway (headway) between services at stops.
    -   Filtering the integrated data by specific date or time ranges.

The final result is a powerful `Feed` object that holds a clean, integrated, and
analysis-ready representation of the entire GTFS schedule.


Columns that might have duplicates between gtfs files: stop_id, route_id
Columns that autoresolve duplicates between gtfs files: trip_id, service_id, shape_id
TODOs:
- TODO when grouping by parent_station shape_direction should be the direction with the most remaining stops and the oposite for
the direction with less remaining stops
- TODO avoid performing non necesary checks at the begining. Do first all the filters and then the checks.
- TODO check that all trips have a route and if not generate it.
- TODO check that trips from stop_times have a trip in trips and same for stops
- TODO add direction_id to routes based on shape direction per shape_id
- TODO finish dealing with shape_id and shapes.txt
- TODO If in a trip_id a stop_id is repeated divide it into 2 trip ids check if this is really needed
- TODO Check service intensity results. Sometimes (Valdemoro, Madrid) there are strange peaks in the plot. 
- TODO Computing speed if service passes to next day the first stops of the next day are needed. Otherwise there are trips with one stop as the rest happens the next day.
- TODO What about services with different timezones?"""
from __future__ import annotations

from ..models import StopTimes, Stops, Trips, Calendar, Routes, Shapes
from ..utils import gtfs_checker
from ..utils import io
from ..representative_date import select_representative_date
from pathlib import Path
from datetime import datetime, time, date, timedelta
from typing import Optional, Union, List
import geopandas as gpd
import polars as pl
import pandas as pd 
import warnings 
import numpy as np 
from ..analysis.filtering import FeedFilteringMixin
from ..analysis.stops import FeedAnalysisMixin
from ..analysis.edges import FeedEdgeAnalysisMixin
from .base import (  # noqa: F401
    SECS_PER_DAY,
)
from .concat import (  # noqa: F401
    concat_feeds,
)
from .feed import (  # noqa: F401
    Feed,
)
from .loading import (  # noqa: F401
    _FeedLoadingMixin,
)
