"""Speed at stops."""
from datetime import datetime, time, date
import polars as pl
import numpy as np
from ...utils import time_parsing






def _fastest_per_stop(gtfs_lf: pl.LazyFrame, by: str, at: str) -> pl.LazyFrame:
    """Keep the fastest row of each group and stop."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.col("speed").fill_null(float('-inf'))
    )
    gtfs_lf = gtfs_lf.sort("speed", nulls_last=False, maintain_order=True)
    gtfs_lf = gtfs_lf.group_by(list(np.unique([by,at])), maintain_order=True).agg(
        pl.col("route_id").last().alias("route_ids"),
        pl.col("speed").last(),
        pl.col("distance_weight").last(),
        pl.col("time_weight").last(),
        pl.col("n_trips").last(),
        pl.col("isin_aoi").last(),
    )
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("speed") == pl.lit(float('-inf')))
        .then(pl.lit(None))
        .otherwise(pl.col("speed"))
        .alias("speed")
    )
    return gtfs_lf


def _slowest_per_stop(gtfs_lf: pl.LazyFrame, by: str, at: str) -> pl.LazyFrame:
    """Keep the slowest row of each group and stop."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.col("speed").fill_null(float('inf'))
    )
    gtfs_lf = gtfs_lf.sort("speed", nulls_last=True, maintain_order=True)
    gtfs_lf = gtfs_lf.group_by(list(np.unique([by,at])), maintain_order=True).agg(
        pl.col("route_id").first().alias("route_ids"),
        pl.col("speed").first(),
        pl.col("distance_weight").first(),
        pl.col("time_weight").first(),
        pl.col("n_trips").first(),
        pl.col("isin_aoi").first(),
    )
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("speed") == pl.lit(float('inf')))
        .then(pl.lit(None))
        .otherwise(pl.col("speed"))
        .alias("speed")
    )
    return gtfs_lf


def _mean_speed_per_stop(gtfs_lf: pl.LazyFrame, by: str, at: str) -> pl.LazyFrame:
    """Trip-weighted mean speed of each group and stop."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("speed").is_null())
        .then(pl.lit(0))
        .otherwise(pl.col("n_trips"))
        .alias("n_trips")
    )
    gtfs_lf = gtfs_lf.group_by(list(np.unique([by, at])), maintain_order=True).agg(
        pl.col("route_id").unique().sort().alias("route_ids"),
        (
            (pl.col("distance_weight").abs() * pl.col("n_trips")).sum()
            / pl.col("n_trips").sum()
        ).alias("distance_weight"),
        (
            (pl.col("time_weight").abs() * pl.col("n_trips")).sum()
            / pl.col("n_trips").sum()
        ).alias("time_weight"),
        pl.col("n_trips").sum().alias("n_trips"),
        pl.col("isin_aoi").any().alias("isin_aoi")
    ).with_columns(
        (
            (pl.col("distance_weight") / 1000) / (pl.col("time_weight") / 3600)
        ).alias("speed")
    )
    return gtfs_lf


class _FeedAnalysisMixinSpeedMixin:
    """Speed at stops."""

    def get_window_distances(
            self,
            date: datetime | date,
            window_min: float = 15,
            distance: str = "straight",
            direction: str = "both",
        ) -> pl.LazyFrame:
        """Distance and time each trip covers in a window around each of its stops.

        All trips of ``date`` are used; the window is cut at the trip's ends.

        Args:
            date: Service date.
            window_min: Minutes on each side of the stop.
            distance: ``"straight"`` (from the stop) or ``"shape"`` (along the shape).
            direction: ``"both"``, ``"forward"`` or ``"backward"``.

        Returns:
            One row per (``trip_id``, ``stop_sequence``) with ``distance_weight`` (m) and ``time_weight`` (s).
        """
        if direction not in ("both", "forward", "backward"):
            raise ValueError(f"direction must be 'both', 'forward' or 'backward', not {direction!r}")
        lf = self.filter(date=date, in_aoi=False, frequencies=True, delete_last_stop=False).select(
            "trip_id", "stop_id", "stop_sequence", "shape_time_traveled", "shape_dist_traveled", "shape_total_travel_time")
        if distance == "straight":
            lf = lf.join(self.stops.lf.select("stop_id", "stop_lat", "stop_lon").unique("stop_id"), on="stop_id", how="left")
        lf = lf.unique(["trip_id", "stop_sequence"])
        secs = int(round(window_min * 60))
        signs = {"both": (1, -1), "forward": (1,), "backward": (-1,)}[direction]
        out = None
        for sign in signs:
            side = time_parsing.time_displacement(lf, secs_disp=sign * secs, distance=distance).select(
                "trip_id", "stop_sequence",
                pl.col("distance_weight").fill_null(0).alias(f"_d{sign}"),
                pl.col("time_weight").fill_null(0).alias(f"_t{sign}"))
            out = side if out is None else out.join(side, on=["trip_id", "stop_sequence"], how="full", coalesce=True)
        d_cols = [f"_d{sign}" for sign in signs]
        t_cols = [f"_t{sign}" for sign in signs]
        return out.select(
            "trip_id", "stop_sequence",
            pl.sum_horizontal([pl.col(c).fill_null(0) for c in d_cols]).alias("distance_weight"),
            pl.sum_horizontal([pl.col(c).fill_null(0) for c in t_cols]).alias("time_weight"),
        )

    def get_speed_at_stops(
            self,
            date: datetime | date,
            start_time: datetime | time = time.min,
            end_time: datetime | time = time.max,
            route_types: list | int | str | None = None,
            by: str = "route_id",
            at: str = "parent_station",
            how: str = "mean",
            direction: str = "both",
            window_min: float = 15,
            distance: str = "straight",
        ) -> pl.DataFrame:
        """Speed in km/h of the trips through each stop, over a window around it.

        Args:
            date: Service date.
            start_time: Window start.
            end_time: Window end.
            route_types: Route type filter.
            by: Line grouping, e.g. ``"route_id"`` or ``"shape_direction"``.
            at: Stop unit: ``"parent_station"`` or ``"stop_id"``.
            how: ``"mean"`` (total distance / total time), ``"max"`` or ``"min"``.
            direction: ``"both"``, ``"forward"`` or ``"backward"``.
            window_min: Minutes on each side of the stop.
            distance: ``"straight"`` or ``"shape"``.

        Returns:
            Rows per stop and group with a ``speed`` column.
        """
        gtfs_lf = self.filter(
            date=date,
            start_time=start_time,
            end_time=end_time,
            route_types=route_types,
            in_aoi=False,
            frequencies=True,
            delete_last_stop=False
        )
        gtfs_lf = gtfs_lf.filter(pl.col(at).is_not_null())
        gtfs_lf = gtfs_lf.join(self.get_window_distances(date, window_min, distance, direction),
                               on=["trip_id", "stop_sequence"], how="left", maintain_order="left")

        gtfs_lf = gtfs_lf.with_columns(
                (
                    (pl.col("distance_weight") / 1000) / (pl.col("time_weight") / 3600)
                ).alias("speed")
            ).with_columns(
                pl.when(
                    pl.col("speed").is_infinite()
                ).then(
                    None
                ).otherwise(
                    pl.col("speed")
                ).alias("speed"),  
            )
        
        if how == "max":
            gtfs_lf = _fastest_per_stop(gtfs_lf, by, at)
        elif how == "min":
            gtfs_lf = _slowest_per_stop(gtfs_lf, by, at)
        elif how == "mean":
            gtfs_lf = _mean_speed_per_stop(gtfs_lf, by, at)
    
        if by == "route_id":
            if "route_ids" in gtfs_lf.collect_schema().names():
                gtfs_lf = gtfs_lf.drop("route_ids")

        else: 
            if how != "mean": 
                if "route_id" not in gtfs_lf.collect_schema().names():
                    gtfs_lf = gtfs_lf.rename({"route_ids":"route_id"})

        gtfs_lf = gtfs_lf.with_columns(
            pl.when(pl.col("speed").is_infinite() | pl.col("speed").is_nan())
            .then(pl.lit(None))
            .otherwise(pl.col("speed"))
            .alias("speed")
        )
        
        gtfs_lf = gtfs_lf.with_columns(
            pl.when(
                pl.col("speed").is_null()
            ).then(pl.lit(None)).otherwise(
                pl.col("time_weight")).alias("time_weight"),
            pl.when(
                pl.col("speed").is_null()
            ).then(pl.lit(None)).otherwise(
                pl.col("distance_weight")).alias("distance_weight")
        )
        
        return gtfs_lf.filter(pl.col("isin_aoi") == True).drop("isin_aoi").collect()
