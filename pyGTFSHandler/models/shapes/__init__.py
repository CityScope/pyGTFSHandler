"""GTFS shapes.txt handling: real polyline geometry, not just straight lines.

What this module does and why:
-------------------------------
`Feed` groups trips into a *synthetic* `shape_id` purely by identical stop
sequence + travel time (see `StopTimes.generate_shape_ids`); this has no
inherent relationship to whatever real `shape_id` a feed's `trips.txt` may
reference, which is what `shapes.txt`'s actual polyline points are keyed by.
`Feed.load_shapes` bridges the two by attaching, to each synthetic group, the
real `shape_id` its member trips actually use (if any/consistent) as a
`real_shape_id` column on `trip_shape_ids_lf`.

Given that, this module:
1.  Reads `shapes.txt` (when present) into `shape_id, shape_pt_sequence,
    shape_pt_lat, shape_pt_lon` -- the actual polyline, not synthesized stop
    coordinates.
2.  For each synthetic shape group whose `real_shape_id` has real polyline
    points, **inserts each of its stops as a vertex** on that polyline at the
    nearest-segment position (computed entirely in polars: a local planar
    projection onto every candidate segment of the same shape, argmin by
    perpendicular distance, no shapely). Groups without a matching real
    shape (missing `shape_id` in trips.txt, no `shapes.txt`, or the
    referenced id isn't in it) fall back to using the stops themselves as a
    straight-line "shape", exactly as before.
3.  Computes `shape_dist_traveled`/`shape_total_distance` directly in
    EPSG:4326 via the haversine formula (`geo_polars.haversine_distance_m`)
    over the combined (real points + inserted stops) sequence -- accurate
    globally, no UTM reprojection, no shapely/geopandas involved in the
    distance math. `shapely`/`geopandas` are only used at the very end, to
    build an optional `GeoDataFrame` (`self.gdf`) of the resulting
    linestrings for callers who want one.

Direction assignment pipeline (`direction_id` from geometry alone):
---------------------------------------------------------------------
Separately from the polyline/distance handling above, this module also
derives a `direction_id` (0/1) for every `(shape_id, stop_id)` row in
`stop_shapes`, purely from geometry -- no reliance on `trips.txt`'s own
`direction_id` field, which real-world feeds frequently leave null or set
inconsistently. The pipeline, in the order data flows through it:

1.  `_reconcile_fwd_bwd` -- per `(station, shape_id)`, forces that shape's
    raw incoming/outgoing bearings through the stop to be exactly 180
    degrees apart, so a lone noisy reading is never trusted over the
    other, and a shape's own antipodal pair is always available to anchor
    the far side of the compass circle at that station.
2.  `_widest_gap_split` (via `_split_angle`) -- pools every shape's
    reconciled bearings at one station and clusters them into two local
    bins by finding the widest gap on the compass circle and splitting at
    its midpoint. The resulting bin numbers (0 vs 1) are only meaningful
    *at that one station*; nothing yet ties "0" at one station to "0" at
    another.
3.  `Shapes._assign_direction_ids_for_route` -- reconciles those
    independent per-station local bins into one consistent, route-wide
    0/1 numbering per `shape_id`, anchored at the most-corroborated
    station and walked outward to every other station in ascending order
    of support. Flags any row whose final value still disagrees with that
    same shape's own majority value as `direction_conflict=True` -- a
    genuine, unresolvable branching ambiguity, not a bug. See its
    docstring for the full step-by-step algorithm.
4.  `Shapes.assign_direction_ids` -- the public entry point: maps every
    `shape_id` to its `route_id`, groups `stop_shapes` by `route_id`, runs
    step 3 per route, and writes the resulting `route_id`/`direction_id`/
    `direction_conflict` columns back onto `self.stop_shapes`.
5.  `Shapes._warn_about_direction_conflict` -- after every route has been
    processed, emits one feed-wide `RuntimeWarning` summarizing how many
    distinct shapes/stops ended up with unresolved conflicts, so a caller
    isn't silently handed inconsistent data."""
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union
import geopandas as gpd
import polars as pl
from ...utils import gtfs_checker
from ...utils import io
from ...utils import geo_polars
from .bearings import (  # noqa: F401
    _reconcile_fwd_bwd,
    _split_angle,
    _widest_gap_split,
)
from .direction import (  # noqa: F401
    _ShapesDirectionMixin,
)
from .generation import (  # noqa: F401
    _ShapesGenerationMixin,
)
from .shapes import (  # noqa: F401
    Shapes,
    TRIP_ROUND_TIME,
)
