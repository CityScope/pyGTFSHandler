"""Speed at stops."""
from datetime import datetime, time, date
import polars as pl
import numpy as np
from ...utils import time_parsing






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

        The trip's position `window_min` minutes after (and/or before) the
        stop is interpolated between the stops that bracket that moment; the
        window is cut at the trip's first and last stop. Every stop of every
        trip running on `date` is used (no time-of-day or area filter), so
        the window can reach stops outside the study area or time window.

        Args:
            date: Service date.
            window_min: Minutes on each side of the stop (default 15).
            distance: `"straight"` (default) -- straight-line distance from
                the stop to the trip's position, so a winding line covers
                less distance in the same time than a direct one; `"shape"`
                -- distance along the shape.
            direction: `"both"` (before + after the stop), `"forward"`
                (after) or `"backward"` (before).

        Returns:
            pl.LazyFrame: one row per (`trip_id`, `stop_sequence`) with
            `distance_weight` (metres) and `time_weight` (seconds).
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
        """Computes the travel speed of the trips passing through each stop.

        Each trip's speed at a stop is measured over a window around it
        (`get_window_distances`), then aggregated per stop.

        Args:
            date: Service date to evaluate.
            start_time: Start of the time window (default midnight).
            end_time: End of the time window (default end of day).
            route_types: Optional route type filter.
            by: Grouping key for aggregating trips into a "line" (e.g.
                `"route_id"` or `"shape_direction"`).
            at: Which stop identity column to report (e.g.
                `"parent_station"` vs raw `"stop_id"`).
            how: Aggregation across trips at a stop (`"mean"`: total
                distance / total time, `"max"`, `"min"`).
            direction: `"both"`, `"forward"` or `"backward"` window.
            window_min: Minutes on each side of the stop (default 15).
            distance: `"straight"` (default) or `"shape"`; see
                `get_window_distances`.

        Returns:
            pl.DataFrame: One row per stop (grouped as requested), with a
            `speed` column (km/h).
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
                               on=["trip_id", "stop_sequence"], how="left")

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
            gtfs_lf = gtfs_lf.with_columns(
                pl.col("speed").fill_null(float('-inf'))
            )
            gtfs_lf = gtfs_lf.sort("speed", nulls_last=False)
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
        elif how == "min":
            gtfs_lf = gtfs_lf.with_columns(
                pl.col("speed").fill_null(float('inf'))
            )
            gtfs_lf = gtfs_lf.sort("speed", nulls_last=True)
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
        elif how == "mean":
            gtfs_lf = gtfs_lf.with_columns(
                pl.when(pl.col("speed").is_null())
                .then(pl.lit(0))
                .otherwise(pl.col("n_trips"))
                .alias("n_trips")
            )
            gtfs_lf = gtfs_lf.group_by(list(np.unique([by, at]))).agg(
                pl.col("route_id").unique().alias("route_ids"),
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
