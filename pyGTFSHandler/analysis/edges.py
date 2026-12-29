# -*- coding: utf-8 -*-
"""Edge-level (stop-to-stop segment) headway/speed analysis methods.

Split out of `analysis/stops.py` to keep files within a readable size. Mixed
into `Feed` alongside `FeedAnalysisMixin` (`class Feed(FeedFilteringMixin,
FeedAnalysisMixin, FeedEdgeAnalysisMixin)`), so `self` is always a fully
constructed `Feed` instance. See `analysis/stops.py` for the per-stop
counterparts of these methods.
"""

from datetime import datetime, time, date, timedelta
from typing import Optional, Union, List
import geopandas as gpd
import polars as pl
import pandas as pd
import warnings
import numpy as np

from ..utils import time_parsing
from ..utils import geo_polars
from ..utils import gtfs_checker
from ..utils import io

SECS_PER_DAY: int = 86400


def _undirected_edge_departures(gtfs_lf: pl.LazyFrame, at: str) -> pl.LazyFrame:
    """Turn stop times into stop-to-stop rows with an undirected ``edge_id``."""
    gtfs_lf = (
        gtfs_lf
        .sort(["trip_id","stop_sequence"], maintain_order=True)
        .with_columns(
            pl.col("stop_id").alias("stop_id_A"),
            pl.col("stop_id").shift(1).over("trip_id").alias("stop_id_B"),
            pl.col("parent_station").alias("parent_station_A"),
            pl.col("parent_station").shift(1).over("trip_id").alias("parent_station_B"),

        )
        .filter(pl.col("stop_id_B").is_not_null())
        .select([
            "stop_id_A",
            "stop_id_B",
            "parent_station_A",
            "parent_station_B",
            "trip_id",
            "route_id",
            "route_type",
            "direction_id",
            "shape_id",
            "shape_direction",
            "shape_direction_backwards",
            "departure_time",
            "arrival_time",
            "stop_sequence",
            "n_trips",
        ])
        .with_columns(
            pl.when(pl.col(f"{at}_A") > pl.col(f"{at}_B")).then(
                pl.concat_str([
                    pl.col(f"{at}_A").cast(pl.Utf8),
                    pl.lit("_stop_A_-_"),
                    pl.col(f"{at}_B").cast(pl.Utf8),
                    pl.lit("_stop_B")
                ])
            ).otherwise(
                pl.concat_str([
                    pl.col(f"{at}_B").cast(pl.Utf8),
                    pl.lit("_stop_A_-_"),
                    pl.col(f"{at}_A").cast(pl.Utf8),
                    pl.lit("_stop_B")
                ])
            ).alias("edge_id"),
            pl.when(pl.col(f"{at}_A") > pl.col(f"{at}_B")).then(
                pl.lit(0)
            ).otherwise(
                pl.lit(1)
            ).alias("direction_id"),
        )
    )
    return gtfs_lf


def _headways_per_edge_group(gtfs_lf: pl.LazyFrame, groupby: list[str], start_sec: int, end_sec: int, at: str) -> pl.LazyFrame:
    """Sum of squared gaps over the window length, in seconds, per edge group."""
    # ---- Compute per-route headway ----
    gtfs_lf = (
        gtfs_lf.sort(["trip_id","stop_sequence"], maintain_order=True)
        .group_by(groupby, maintain_order=True)
        .agg(
            pl.col("route_id").unique().sort().alias("route_ids"),
            pl.col("departure_time").sort().alias("departure_times"),
            geo_polars.mean_angle("shape_direction").alias("shape_direction"),
            geo_polars.mean_angle("shape_direction_backwards").alias("shape_direction_backwards"),
            (
                (pl.col("departure_time").min() - start_sec)
                + (end_sec - pl.col("departure_time").max())
            ).alias("initial_headway"),    
            pl.col(at+"_A").first(), 
            pl.col(at+"_B").first(),  
            pl.col("n_trips").sum().alias("n_trips"),
        )
    )

    gtfs_lf = (
        gtfs_lf.with_columns(
            (
                (
                    (pl.col("departure_times").list.diff(null_behavior="drop"))
                    .list.eval(pl.element().pow(2))
                    .list.sum()
                    + pl.col("initial_headway") ** 2
                )
                / (end_sec - start_sec)
            ).alias("headway")
        )
        .drop("initial_headway")
        .collect()
        .lazy()
    )
    return gtfs_lf


def _best_edge_headway(gtfs_lf: pl.LazyFrame, at: str) -> pl.LazyFrame:
    """Keep the values of the group with the lowest headway of each edge."""
    gtfs_lf = gtfs_lf.group_by("edge_id", maintain_order=True).agg(
        [
            pl.col("route_ids").sort_by(
                "headway",  
                nulls_last=True,
                maintain_order=True
            ).first().alias("route_ids"),
            pl.col("shape_direction").sort_by(
                "headway",  
                nulls_last=True,
                maintain_order=True
            ).first().alias("shape_direction"),
            pl.col("headway").min().alias("headway"),
            pl.col(at+"_A").sort_by(
                "headway",  
                nulls_last=True,
                maintain_order=True
            ).first().alias(at+"_A"),
            pl.col(at+"_B").sort_by(
                "headway",  
                nulls_last=True,
                maintain_order=True
            ).first().alias(at+"_B"),
            pl.col("direction_id").sort_by(
                "headway",  
                nulls_last=True,
                maintain_order=True
            ).first().alias("direction_id"),
            pl.col("n_trips").sort_by(
                "headway",  
                nulls_last=True,
                maintain_order=True
            ).first().alias("n_trips"),
        ]
    )
    return gtfs_lf


def _added_edge_headway(mix_directions: bool, gtfs_lf: pl.LazyFrame, at: str) -> pl.LazyFrame:
    """Add service frequencies per edge, by direction unless mixed."""
    if mix_directions == False:
        # Pick best headway within each directional group
        gtfs_lf = gtfs_lf.group_by("edge_id","direction_id", maintain_order=True).agg(
            [
                pl.col("route_ids").explode().unique().sort().alias("route_ids"),
                (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                pl.col("shape_direction").explode().unique().sort().alias("shape_directions"),
                pl.col(at+"_A").first().alias(at+"_A"),
                pl.col(at+"_B").first().alias(at+"_B"),
                pl.col("n_trips").sum().alias("n_trips"),
            ]
        )
        gtfs_lf = gtfs_lf.group_by("edge_id", maintain_order=True).agg(
            [
                pl.col("route_ids").sort_by(
                    "headway",  
                    nulls_last=True,
                    maintain_order=True
                ).first().alias("route_ids"),
                pl.col("shape_directions").sort_by(
                    "headway",  
                    nulls_last=True,
                    maintain_order=True
                ).first().alias("shape_directions"),
                pl.col("headway").min().alias("headway"),
                pl.col(at+"_A").sort_by(
                    "headway",  
                    nulls_last=True,
                    maintain_order=True
                ).first().alias(at+"_A"),
                pl.col(at+"_B").sort_by(
                    "headway",  
                    nulls_last=True,
                    maintain_order=True
                ).first().alias(at+"_B"),
                pl.col("direction_id").sort_by(
                    "headway",  
                    nulls_last=True,
                    maintain_order=True
                ).first().alias("direction_id"),
                pl.col("n_trips").sort_by(
                    "headway",  
                    nulls_last=True,
                    maintain_order=True
                ).first().alias("n_trips"),
            ]
        )
    else:
        gtfs_lf = gtfs_lf.group_by("edge_id", maintain_order=True).agg(
            [
                pl.col("route_ids").explode().unique().sort().alias("route_ids"),
                (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                pl.col("shape_direction").explode().unique().sort().alias("shape_directions"),
                pl.col(at+"_A").first().alias(at+"_A"),
                pl.col(at+"_B").first().alias(at+"_B"),
                pl.col("direction_id").unique().sort().alias("direction_id"),
                pl.col("n_trips").sum().alias("n_trips"),
            ]
        )
    return gtfs_lf


def _edge_rows_with_speed(gtfs_lf: pl.LazyFrame, at: str) -> pl.LazyFrame:
    """Turn stop times into stop-to-stop rows with speed and ``edge_id``."""
    gtfs_lf = (
        gtfs_lf
        .sort(["trip_id","stop_sequence"], maintain_order=True)
        .with_columns(
            pl.col("stop_id").alias("stop_id_A"),
            pl.col("stop_id").shift(1).over("trip_id").alias("stop_id_B"),
            pl.col("parent_station").alias("parent_station_A"),
            pl.col("parent_station").shift(1).over("trip_id").alias("parent_station_B"),
            (
                pl.col("shape_dist_traveled").shift(1).over("trip_id")-pl.col("shape_dist_traveled")
            ).alias("distance_weight"),
            (
                pl.col("departure_time").shift(1).over("trip_id")-pl.col("departure_time")
            ).alias("time_weight"),

        )
        .filter(pl.col("stop_id_B").is_not_null())
        .select([
            "stop_id_A",
            "stop_id_B",
            "parent_station_A",
            "parent_station_B",
            "trip_id",
            "route_id",
            "route_type",
            "direction_id",
            "shape_id",
            "shape_direction",
            "shape_direction_backwards",
            "departure_time",
            "arrival_time",
            "stop_sequence",
            "distance_weight",
            "time_weight",
            "n_trips",
        ])
        .with_columns(
            (
                (pl.col("distance_weight") / 1000) / (pl.col("time_weight") / 3600)
            ).alias("speed"),
            pl.when(pl.col(f"{at}_A") > pl.col(f"{at}_B")).then(
                pl.concat_str([
                    pl.col(f"{at}_A").cast(pl.Utf8),
                    pl.lit("_stop_A_-_"),
                    pl.col(f"{at}_B").cast(pl.Utf8),
                    pl.lit("_stop_B")
                ])
            ).otherwise(
                pl.concat_str([
                    pl.col(f"{at}_B").cast(pl.Utf8),
                    pl.lit("_stop_A_-_"),
                    pl.col(f"{at}_A").cast(pl.Utf8),
                    pl.lit("_stop_B")
                ])
            ).alias("edge_id"),
            pl.when(pl.col(f"{at}_A") > pl.col(f"{at}_B")).then(
                pl.lit(0)
            ).otherwise(
                pl.lit(1)
            ).alias("direction_id"),
        )
    )
    return gtfs_lf


def _fastest_per_edge(gtfs_lf: pl.LazyFrame, by: str, at: str) -> pl.LazyFrame:
    """Keep the fastest row of each group and edge."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.col("speed").fill_null(float('-inf'))
    )
    gtfs_lf = gtfs_lf.group_by(list(np.unique([by,"edge_id"])), maintain_order=True).agg(
        pl.col("route_id").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last().alias("route_ids"),
        pl.col("speed").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last(),
        pl.col("distance_weight").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last(),
        pl.col("time_weight").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last(),
        pl.col(at+"_A").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last(), 
        pl.col(at+"_B").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last(),  
        pl.col("n_trips").sort_by(
            "speed",  
            nulls_last=False,
            maintain_order=True
        ).last().alias("n_trips"),
    )
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("speed") == pl.lit(float('-inf')))
        .then(pl.lit(None))
        .otherwise(pl.col("speed"))
        .alias("speed")
    )
    return gtfs_lf


def _slowest_per_edge(gtfs_lf: pl.LazyFrame, by: str, at: str) -> pl.LazyFrame:
    """Keep the slowest row of each group and edge."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.col("speed").fill_null(float('inf'))
    )
    gtfs_lf = gtfs_lf.group_by(list(np.unique([by,"edge_id"])), maintain_order=True).agg(
        pl.col("route_id").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first().alias("route_ids"),
        pl.col("speed").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first(),
        pl.col("distance_weight").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first(),
        pl.col("time_weight").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first(),
        pl.col(at+"_A").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first(), 
        pl.col(at+"_B").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first(), 
        pl.col("n_trips").sort_by(
            "speed",  
            nulls_last=True,
            maintain_order=True
        ).first().alias("n_trips"), 
    ) 
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("speed") == pl.lit(float('inf')))
        .then(pl.lit(None))
        .otherwise(pl.col("speed"))
        .alias("speed")
    )
    return gtfs_lf


def _mean_speed_per_edge(gtfs_lf: pl.LazyFrame, by: str, at: str) -> pl.LazyFrame:
    """Trip-weighted mean speed of each group and edge."""
    gtfs_lf = gtfs_lf.with_columns(
        pl.when(pl.col("speed").is_null())
        .then(pl.lit(0))
        .otherwise(pl.col("n_trips"))
        .alias("n_trips")
    )
    gtfs_lf = gtfs_lf.group_by(list(np.unique([by,"edge_id"])), maintain_order=True).agg(
        pl.col("route_id").unique().sort().alias("route_ids"),
        (
            (pl.col("distance_weight").abs() * pl.col("n_trips")).sum()
            / pl.col("n_trips").sum()
        ).alias("distance_weight"),
        (
            (pl.col("time_weight").abs() * pl.col("n_trips")).sum()
            / pl.col("n_trips").sum()
        ).alias("time_weight"),
        pl.col(at+"_A").first(), 
        pl.col(at+"_B").first(),  
        pl.col("n_trips").sum().alias("n_trips"),
    ).with_columns(
        (
            (pl.col("distance_weight") / 1000) / (pl.col("time_weight") / 3600)
        ).alias("speed"),
    )
    return gtfs_lf


class FeedEdgeAnalysisMixin:
    """Mixin providing Feed.get_headway_at_edges/get_speed_at_edges."""

    def get_headway_at_edges(            
            self,
            date: datetime | date,
            start_time: datetime | time = time.min,
            end_time: datetime | time = time.max,
            route_types: list | int | str | None = None,
            by: str = "edge_id",
            at: str = "parent_station",
            how: str = "all",
            min_trips:int=2,
            mix_directions:bool=False,
        ) -> pl.DataFrame:
        """Headway in minutes per stop-to-stop edge, direction ignored.

        Args:
            date: Service date.
            start_time: Window start.
            end_time: Window end.
            route_types: Route type filter.
            by: Line grouping before combining: ``"edge_id"``, ``"route_id"``, ``"shape_direction"``...
            at: Stop column defining the edges: ``"parent_station"`` or ``"stop_id"``.
            how: ``"all"`` (one row per edge, group and direction; ``"mean"`` is the same), ``"best"`` (lowest
                headway) or ``"add"`` (frequencies added).
            min_trips: Rows are kept only with more trips than this.
            mix_directions: With ``how="add"``, add both directions together.

        Returns:
            Rows per edge with a ``headway`` column.

        Raises:
            ValueError: On any other ``how``.
            Exception: If the grouping columns are missing.
        """
        if how not in ('all', 'mean', 'best', 'add'):
            raise ValueError(f"how must be 'all', 'mean', 'best' or 'add', got {how!r}")
        gtfs_lf = self.filter(
            date=date,
            start_time=start_time,
            end_time=end_time,
            route_types=route_types,
            in_aoi=False,
            frequencies=False,
            delete_last_stop=False
        )
        gtfs_lf = gtfs_lf.filter(pl.col(at).is_not_null())

        start_sec = time_parsing.time_to_seconds(start_time)
        end_sec = time_parsing.time_to_seconds(end_time)

        gtfs_lf = _undirected_edge_departures(gtfs_lf, at)

        # Collect columns required for grouping
        groupby = list(np.unique(["edge_id", by, "direction_id"]))

        # Schema validation
        missing = [col for col in groupby if col not in gtfs_lf.collect_schema().names()]
        if missing:
            raise Exception(f"Missing required columns {missing} in GTFS schema.")

        gtfs_lf = _headways_per_edge_group(gtfs_lf, groupby, start_sec, end_sec, at)

        if by == "edge_id":
            by = "route_id"
        # ----------------------------------------------------------
        # HOW-aggregation for route-based method (grouped at bottom)
        # ----------------------------------------------------------
        if how == "best":
            gtfs_lf = _best_edge_headway(gtfs_lf, at)

        elif how == "add":
            gtfs_lf = _added_edge_headway(mix_directions, gtfs_lf, at)


        else:  # how == "all"
            gtfs_lf = gtfs_lf.drop("departure_times")
            if by == "route_id":
                gtfs_lf = gtfs_lf.drop("route_ids")

        gtfs_lf = gtfs_lf.with_columns(
            (pl.col("headway") / 60).alias("headway")
        ).filter(pl.col("n_trips") > min_trips)

        return gtfs_lf.collect()


    def get_speed_at_edges(            
            self,
            date: datetime | date,
            start_time: datetime | time = time.min,
            end_time: datetime | time = time.max,
            route_types: list | int | str | None = None,
            by: str = "edge_id",
            at: str = "parent_station",
            how: str = "mean",
            min_trips: int | None = None,
        ) -> pl.DataFrame:
        """Speed in km/h per stop-to-stop edge, direction ignored.

        Args:
            date: Service date.
            start_time: Window start.
            end_time: Window end.
            route_types: Route type filter.
            by: Line grouping kept together with ``edge_id``.
            at: Stop column defining the edges.
            how: ``"mean"`` (trip weighted), ``"max"``, ``"min"`` or ``"all"`` (every trip's row, not aggregated).
            min_trips: If given, keep only rows with more trips than this.

        Returns:
            Rows per edge with ``distance_weight`` (m), ``time_weight`` (s) and ``speed``.

        Raises:
            ValueError: On any other ``how``.
        """
        if how not in ('mean', 'max', 'min', 'all'):
            raise ValueError(f"how must be 'mean', 'max', 'min' or 'all', got {how!r}")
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
        gtfs_lf = _edge_rows_with_speed(gtfs_lf, at)

        if how == "max":
            gtfs_lf = _fastest_per_edge(gtfs_lf, by, at)
        elif how == "min":
            gtfs_lf = _slowest_per_edge(gtfs_lf, by, at)
        elif how == "mean":
            gtfs_lf = _mean_speed_per_edge(gtfs_lf, by, at)

        if by == "route_id":
            if "route_ids" in gtfs_lf.collect_schema().names():
                gtfs_lf = gtfs_lf.drop("route_ids")
        else: 
            if how != "mean": 
                if "route_id" not in gtfs_lf.collect_schema().names():
                    gtfs_lf = gtfs_lf.rename({"route_ids":"route_id"})

        if min_trips is not None:
            gtfs_lf = gtfs_lf.filter(pl.col("n_trips") > min_trips)

        return gtfs_lf.collect()


