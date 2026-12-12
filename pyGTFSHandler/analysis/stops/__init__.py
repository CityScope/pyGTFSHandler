"""Per-stop service-intensity/headway/speed analysis methods.

Split out of feed.py (which had grown past ~2700 lines) to keep individual
files within a readable size, per the refactor plan's file-size discipline.
These methods are mixed into `Feed` via multiple inheritance in `feed.py`
(`class Feed(FeedFilteringMixin, FeedAnalysisMixin, FeedEdgeAnalysisMixin)`),
so `self` here is always a fully-constructed `Feed` instance with `self.lf`,
`self.calendar`, `self.stops`, `self.stop_times`, etc. already populated --
these are not usable as a standalone class. See `analysis/edges.py` for the
edge-level (stop-to-stop segment) counterparts of these methods."""
from datetime import datetime, time, date, timedelta
from typing import Optional, Union, List
import geopandas as gpd
import polars as pl
import pandas as pd
import warnings
import numpy as np
from ...utils import time_parsing
from ...utils import geo_polars
from ...utils import gtfs_checker
from ...utils import io
from .analysis import (  # noqa: F401
    FeedAnalysisMixin,
    SECS_PER_DAY,
)
from .headway import (  # noqa: F401
    _FeedAnalysisMixinHeadwayMixin,
)
from .intensity import (  # noqa: F401
    _FeedAnalysisMixinIntensityMixin,
)
from .labels import (  # noqa: F401
    _FeedAnalysisMixinLabelsMixin,
)
from .speed import (  # noqa: F401
    _FeedAnalysisMixinSpeedMixin,
)
