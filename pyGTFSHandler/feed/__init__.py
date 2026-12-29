"""``Feed``: load a GTFS dataset into one schedule table and analyse it.

It loads stops, trips, routes, calendar, stop times and shapes into model classes, filters them (area,
dates, times, route types, ids) and joins them into the LazyFrame ``self.lf``. Trips from
``frequencies.txt`` are added to the trips, missing stop times are interpolated along the shape, and stop
times after midnight carry a ``day_offset``. ``stop_id`` and ``route_id`` may repeat between GTFS
folders; ``trip_id``, ``service_id`` and ``shape_id`` are made unique.

Known limits: platforms under one ``parent_station`` can get different directions; checks run before all
filters are applied; a trip visiting a stop twice is not split; service intensity can show spikes in some
feeds; speeds at the last stops before midnight can miss the next day's stops; agency timezones are ignored.
"""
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
