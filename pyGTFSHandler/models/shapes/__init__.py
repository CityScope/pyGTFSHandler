"""Shape geometry from shapes.txt and the bearings at its stops.

``Feed`` builds synthetic ``shape_id``s from identical stop sequence and travel time
(``StopTimes.generate_shape_ids``); ``Feed.load_shapes`` attaches to each the ``real_shape_id`` of its
trips on ``trip_shape_ids_lf``. Its stops are inserted into the real polyline at the nearest segment
(polars, local planar projection); without a real shape the stops themselves form a straight-line shape.
Distances are haversine on EPSG:4326; shapely and geopandas only build the optional ``self.gdf``.

The direction of a trip comes from its stop pattern (``utils.stop_patterns``), not from the shape.
"""
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union
import geopandas as gpd
import polars as pl
from ...utils import gtfs_checker
from ...utils import io
from ...utils import geo_polars
from .generation import (  # noqa: F401
    _ShapesGenerationMixin,
)
from .shapes import (  # noqa: F401
    Shapes,
    TRIP_ROUND_TIME,
)
