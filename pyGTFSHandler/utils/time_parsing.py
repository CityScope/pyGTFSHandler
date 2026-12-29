# -*- coding: utf-8 -*-
"""Time parsing and along-trip interpolation.

``normalize_time_expr`` lives here to avoid an import cycle between ``stop_times`` and ``frequencies``.
``time_to_seconds`` converts times to seconds since midnight. ``time_displacement`` finds the distance each
trip reaches ``secs_disp`` seconds after each stop (``join_asof`` on its own stops), for speed analysis.
"""

from datetime import datetime, time
from typing import Union

import math
import polars as pl

SECS_PER_DAY: int = 86400


def time_to_seconds(t: Union[datetime, time]) -> int:
    """Convert datetime/time object to seconds since midnight.

    Args:
        t: A time or datetime.

    Returns:
        Seconds since midnight.
    """
    if isinstance(t, datetime):
        t = t.time()
    return t.hour * 3600 + t.minute * 60 + t.second


def normalize_time_expr(col: str) -> pl.Expr:
    """Normalizes a GTFS-style time column into a clean `"HH:MM:SS"` string.

    Args:
        col: Name of the column to normalize (e.g. `"arrival_time"`,
            `"start_time"`).

    Returns:
        pl.Expr: `null` for empty/null input, `"None"` (the literal string,
        used as a sentinel by callers to distinguish "malformed" from "was
        genuinely blank") for anything that doesn't match `H(:MM(:SS))`,
        otherwise the zero-padded `"HH:MM:SS"` form. Hours are not clamped
        to 24, so GTFS's `>=24:00:00` overnight convention round-trips
        through this function unchanged.
    """
    # Cast to Utf8 and remove unwanted characters
    cleaned = pl.col(col).cast(pl.Utf8).str.replace_all(r'[^0-9:]', '')

    # Split into exactly 3 parts → struct
    parts_struct = cleaned.str.split_exact(":", 3)

    # Fields safely
    h = parts_struct.struct.field("field_0").fill_null("0").cast(pl.Utf8).str.zfill(2)
    m = parts_struct.struct.field("field_1").fill_null("0").cast(pl.Utf8).str.zfill(2)
    s = parts_struct.struct.field("field_2").fill_null("0").cast(pl.Utf8).str.zfill(2)

    # Valid pattern: 1-2 digits, optional :1-2 digits, optional :1-2 digits
    is_valid = cleaned.str.contains(r'^\d{1,2}(:\d{1,2}){0,2}$')

    # Handle empty strings or nulls
    is_empty_or_null = pl.col(col).is_null() | (pl.col(col) == "")

    # Combine parts safely
    result = pl.when(is_empty_or_null).then(pl.lit(None)) \
               .when(is_valid).then(h + ":" + m + ":" + s) \
               .otherwise(pl.lit("None"))

    return result


def _join_time_bounds(gtfs_lf: pl.LazyFrame, secs_disp: float, xy_lb: str, xy_ub: str) -> pl.LazyFrame:
    """Set the target time and join the trip rows just before and after it."""
    gtfs_lf = gtfs_lf.with_columns(
        (pl.col("shape_time_traveled") + secs_disp).alias("target_time")
    )
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(
            pl.col("target_time") < 0
        ).then(
            pl.lit(0)
        ).otherwise(
            pl.col("target_time")
        ).alias("target_time"),
    )
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(
            pl.col("target_time") > pl.col("shape_total_travel_time")
        ).then(
            pl.col("shape_total_travel_time")
        ).otherwise(
            pl.col("target_time")
        ).alias("target_time"),
    )
    # `target_time` is `shape_time_traveled + secs_disp`, a per-trip
    # monotonic shift of the column we sort by, so it is already sorted
    # within each `trip_id` group -- `check_sortedness` can't verify this
    # itself once a `by` group is involved (hence disabled here) but the
    # invariant holds regardless.
    gtfs_lf = gtfs_lf.sort(["trip_id", "shape_time_traveled"])
    gtfs_lf = gtfs_lf.join_asof(
        gtfs_lf.select([
            "trip_id",
            pl.col("shape_time_traveled").alias("t_lb"),
            pl.col("shape_dist_traveled").alias("d_lb"),
            *xy_lb,
        ]),
        left_on="target_time",
        right_on="t_lb",
        by="trip_id",
        strategy="backward",
        check_sortedness=False,
    ).sort(["trip_id", "shape_time_traveled"])

    gtfs_lf = gtfs_lf.join_asof(
        gtfs_lf.select([
            "trip_id",
            pl.col("shape_time_traveled").alias("t_ub"),
            pl.col("shape_dist_traveled").alias("d_ub"),
            *xy_ub,
        ]),
        left_on="target_time",
        right_on="t_ub",
        by="trip_id",
        strategy="forward",
        check_sortedness=False,
    )
    return gtfs_lf


def _fix_time_bounds(gtfs_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Null incomplete bounds and pin the bounds at the trip's two ends."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("d_lb").is_null())
            .then(
                pl.lit(None)
            ).otherwise(
                pl.col("t_lb")
            ).alias("t_lb"),
        pl.when(pl.col("t_lb").is_null())
            .then(
                pl.lit(None)
            ).otherwise(
                pl.col("d_lb")
            ).alias("d_lb"),
        pl.when(pl.col("d_ub").is_null())
            .then(
                pl.lit(None)
            ).otherwise(
                pl.col("t_ub")
            ).alias("t_ub"),
        pl.when(pl.col("t_ub").is_null())
            .then(
                pl.lit(None)
            ).otherwise(
                pl.col("d_ub")
            ).alias("d_ub"),
    )

    gtfs_lf = gtfs_lf.with_columns(
        pl.when(
            pl.col("target_time") == 0
        ).then(
            pl.col("shape_time_traveled")
        ).otherwise(
            pl.col("t_ub")
        ).alias("t_ub"),
        pl.when(
            pl.col("target_time") == pl.col("shape_total_travel_time")
        ).then(
            pl.col("shape_time_traveled")
        ).otherwise(
            pl.col("t_lb")
        ).alias("t_lb"),
        pl.when(
            pl.col("target_time") == 0
        ).then(
            pl.col("shape_dist_traveled")
        ).otherwise(
            pl.col("d_ub")
        ).alias("d_ub"),
        pl.when(
            pl.col("target_time") == pl.col("shape_total_travel_time")
        ).then(
            pl.col("shape_dist_traveled")
        ).otherwise(
            pl.col("d_lb")
        ).alias("d_lb"),
    )
    return gtfs_lf


def _add_interpolated_dist(gtfs_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Interpolate the distance travelled at the target time."""
    # A missing side of the window stays null (not filled with the row's own
    # point, which can invert t_lb and t_ub): use the known side. t_lb == t_ub
    # (target time on a stop's own time) takes d_lb, avoiding 0 / 0.
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("t_lb").is_null() & pl.col("t_ub").is_null())
        .then(pl.lit(None))
        .when(pl.col("t_lb").is_null())
        .then(pl.col("d_ub"))
        .when(pl.col("t_ub").is_null())
        .then(pl.col("d_lb"))
        .when(pl.col("t_lb") == pl.col("t_ub"))
        .then(pl.col("d_lb"))
        .otherwise(
            pl.col("d_lb")
            + (
                (pl.col("d_ub") - pl.col("d_lb"))
                / (pl.col("t_ub") - pl.col("t_lb"))
            )
            * (pl.col("target_time") - pl.col("t_lb"))
        )
        .alias("_interpolated_dist")
    )
    return gtfs_lf


def _add_straight_dist(straight: bool, gtfs_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add the straight distance to the position at the target time."""
    if straight:
        own0 = pl.col("target_time") == 0
        own1 = pl.col("target_time") == pl.col("shape_total_travel_time")
        gtfs_lf = gtfs_lf.with_columns(
            pl.when(own0).then(pl.col("stop_lat")).otherwise(pl.col("lat_ub")).alias("lat_ub"),
            pl.when(own0).then(pl.col("stop_lon")).otherwise(pl.col("lon_ub")).alias("lon_ub"),
            pl.when(own1).then(pl.col("stop_lat")).otherwise(pl.col("lat_lb")).alias("lat_lb"),
            pl.when(own1).then(pl.col("stop_lon")).otherwise(pl.col("lon_lb")).alias("lon_lb"),
        )
        frac = ((pl.col("target_time") - pl.col("t_lb")) / (pl.col("t_ub") - pl.col("t_lb")))
        pos = lambda lb, ub: (  # noqa: E731
            pl.when(pl.col("t_lb").is_null() & pl.col("t_ub").is_null()).then(pl.lit(None))
            .when(pl.col("t_lb").is_null()).then(pl.col(ub))
            .when(pl.col("t_ub").is_null() | (pl.col("t_lb") == pl.col("t_ub"))).then(pl.col(lb))
            .otherwise(pl.col(lb) + (pl.col(ub) - pl.col(lb)) * frac)
        )
        gtfs_lf = gtfs_lf.with_columns(pos("lat_lb", "lat_ub").alias("_lat"), pos("lon_lb", "lon_ub").alias("_lon"))
        r = math.pi / 180.0
        a = ((pl.col("_lat") - pl.col("stop_lat")) * r / 2).sin() ** 2 + (pl.col("stop_lat") * r).cos() * (pl.col("_lat") * r).cos() * (
            (pl.col("_lon") - pl.col("stop_lon")) * r / 2).sin() ** 2
        gtfs_lf = gtfs_lf.with_columns((2 * 6371008.8 * a.sqrt().clip(upper_bound=1.0).arcsin()).alias("_straight_dist"))
    return gtfs_lf


def _clear_invalid_weights(gtfs_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Null both weights when either is missing or not finite."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(
            pl.col("time_weight").is_infinite() | pl.col("time_weight").is_nan()
        ).then(
            pl.lit(None)
        ).otherwise(
            pl.col("time_weight")
        ).alias("time_weight"),

        pl.when(
            pl.col("distance_weight").is_infinite() | pl.col("distance_weight").is_nan()
        ).then(
            pl.lit(None)
        ).otherwise(
            pl.col("distance_weight")
        ).alias("distance_weight"),
    )

    gtfs_lf = gtfs_lf.with_columns(
        pl.when(
            pl.col("time_weight").is_null()
        ).then(
            pl.lit(None)
        ).otherwise(
            pl.col("distance_weight")
        ).alias("distance_weight"),
        pl.when(
            pl.col("distance_weight").is_null()
        ).then(
            pl.lit(None)
        ).otherwise(
            pl.col("time_weight")
        ).alias("time_weight")
    )
    return gtfs_lf


def time_displacement(gtfs_lf: pl.LazyFrame, secs_disp: float, distance: str = "shape") -> pl.LazyFrame:
    """Distance a trip covers between each stop and the moment ``secs_disp`` seconds later (or earlier, if negative).

    For every stop-time row the trip's position at ``shape_time_traveled + secs_disp`` is interpolated between the two stops of the trip
    that bracket that moment (clamped to the trip's start and end).

    Args:
        gtfs_lf: Feed-style LazyFrame with ``trip_id``, ``shape_time_traveled``, ``shape_dist_traveled`` and ``shape_total_travel_time``;
            with ``distance="straight"`` also ``stop_lat`` and ``stop_lon``.
        secs_disp: Time shift in seconds (positive: later, negative: earlier).
        distance: ``"shape"`` -- distance along the shape (``shape_dist_traveled``); ``"straight"`` -- straight-line (great-circle) distance
            from the stop to the interpolated position, so a winding line covers less distance in the same time than a direct one.

    Returns:
        The frame with ``time_weight`` (seconds) and ``distance_weight`` (metres) added.
    """
    if distance not in ("shape", "straight"):
        raise ValueError(f"distance must be 'shape' or 'straight', not {distance!r}")
    straight = distance == "straight"
    xy_lb = [pl.col("stop_lat").alias("lat_lb"), pl.col("stop_lon").alias("lon_lb")] if straight else []
    xy_ub = [pl.col("stop_lat").alias("lat_ub"), pl.col("stop_lon").alias("lon_ub")] if straight else []
    gtfs_lf = _join_time_bounds(gtfs_lf, secs_disp, xy_lb, xy_ub)

    gtfs_lf = _fix_time_bounds(gtfs_lf)
    
    gtfs_lf = _add_interpolated_dist(gtfs_lf)

    gtfs_lf = _add_straight_dist(straight, gtfs_lf)

    gtfs_lf = gtfs_lf.with_columns(
        # Time: always known.
        (pl.col("target_time") - pl.col("shape_time_traveled")).abs().alias("time_weight"),

        # Calculate "distance" -- null only when *neither* side of the
        # window found a match at all (should not happen in practice, since
        # a trip's own row is always a candidate match for itself; handled
        # defensively regardless).
        (pl.col("_straight_dist") if straight else (pl.col("_interpolated_dist") - pl.col("shape_dist_traveled")).abs()).alias("distance_weight"),
    ).drop(["_interpolated_dist"] + (["_lat", "_lon", "_straight_dist", "lat_lb", "lon_lb", "lat_ub", "lon_ub"] if straight else []))#.drop(["d_lb","d_ub","t_lb","t_ub", "target_time"])

    gtfs_lf = _clear_invalid_weights(gtfs_lf)

    return gtfs_lf
