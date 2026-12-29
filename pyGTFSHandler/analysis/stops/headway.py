"""Headway at stops."""
from datetime import datetime, time, date
import polars as pl
import warnings
from typing import TYPE_CHECKING
import numpy as np
from ...utils import time_parsing
from ...utils import geo_polars

if TYPE_CHECKING:  # annotations only
    from ...feed import Feed






def _filter_departures(
    self: 'Feed',
    lf: pl.LazyFrame,
    date: datetime | date | None,
    start_time: datetime | time,
    end_time: datetime | time,
    route_types: list[int] | int | str | None,
    in_aoi: bool,
    frequencies: bool,
    delete_last_stop: bool,
    at: str,
) -> pl.LazyFrame:
    """Filter the service and keep rows with a stop id and a finite departure time."""
    # --------------------
    # Base GTFS filtering
    # --------------------
    gtfs_lf = self._filter(
        lf,
        date=date,
        start_time=start_time,
        end_time=end_time,
        route_types=route_types,
        in_aoi=in_aoi,
        frequencies=frequencies,
        delete_last_stop=delete_last_stop
    )
    gtfs_lf = gtfs_lf.filter(pl.col(at).is_not_null())
    gtfs_lf = gtfs_lf.with_columns(
        pl.col("departure_time").cast(pl.Float64,strict=False)
    ).filter(
        pl.col("departure_time").is_not_null() & 
        pl.col("departure_time").is_not_nan() & 
        pl.col("departure_time").is_finite()
    )
    return gtfs_lf


def _headways_per_group(gtfs_lf: pl.LazyFrame, groupby: list[str], start_sec: int, end_sec: int) -> pl.LazyFrame:
    """Collect departures per group; headway = sum of squared gaps / window length, in seconds."""
    # ---- Compute per-route headway ----
    gtfs_lf = (
        gtfs_lf.sort("stop_sequence", maintain_order=True)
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
        )
    )

    gtfs_lf = (
        gtfs_lf
        .with_columns(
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
        .with_columns(
            pl.col("direction_id").cast(int).alias("direction_id") # Cast fails if none !!!!!!!!!!!!!!!!!!!
        )
        .collect()
        .lazy()
    )
    return gtfs_lf


def _combine_route_headways(how: str, gtfs_lf: pl.LazyFrame, at: str, mix_directions: bool, by: str) -> pl.LazyFrame:
    """Combine group headways per stop as ``how`` asks."""
    # ----------------------------------------------------------
    # HOW-aggregation for route-based method (grouped at bottom)
    # ----------------------------------------------------------
    if how == "best":
        gtfs_lf = gtfs_lf.sort("headway", nulls_last=True, maintain_order=True)
        gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(
            [
                pl.col("route_ids").first(),
                pl.col("shape_direction").first(),
                pl.col("direction_id").first().cast(int),
                pl.col("headway").first(),
            ]
        )
    elif how == "add":
        if mix_directions == False:
            # Pick best headway within each directional group
            gtfs_lf = gtfs_lf.group_by(at,"direction_id", maintain_order=True).agg(
                [
                    pl.col("route_ids").explode().unique().sort().alias("route_ids"),
                    (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                    pl.col("shape_direction").explode().unique().sort().alias("shape_directions"),
                ]
            )
            gtfs_lf = gtfs_lf.sort("headway", nulls_last=True, maintain_order=True)
            gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(
                [
                    pl.col("route_ids").first(),
                    pl.col("shape_directions").first(),
                    pl.col("direction_id").first(),
                    pl.col("headway").first(),
                ]
            )
        else:
            gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(
                [
                    pl.col("route_ids").explode().unique().sort().alias("route_ids"),
                    (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                    pl.col("shape_direction").explode().unique().sort().alias("shape_directions"),
                    pl.col("direction_id")
                        .explode()
                        .unique().sort()
                        .drop_nulls()
                        .cast(int)
                        .alias("direction_ids"),
                ]
            )


    else:  # how == "all"
        gtfs_lf = gtfs_lf.drop("departure_times").with_columns(
            pl.col("direction_id").cast(int).alias("direction_id")
        )
        if by == "route_id":
            # "route_id" (the group-by key) and "route_ids" (the
            # aggregated column) would otherwise collide once
            # "route_ids" is renamed to "route_id" below.
            gtfs_lf = gtfs_lf.drop("route_id")
    return gtfs_lf


def _apply_direction_method(direction_method: str, gtfs_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Set ``shape_direction`` from the forward, backward or mean bearing."""
    # Force forward/backward exactly 180 degrees apart before clustering
    # -- only `shape_direction` (forward) is ever used downstream here
    # (the widest-gap split and every sector assignment work off it
    # alone), so `direction_method` only needs to decide what
    # `shape_direction` itself becomes; there's no separate output
    # column for backward to keep in sync.
    if direction_method == "forward":
        # Forward trusted as-is; whatever correction would be needed
        # is implicitly left for backward to absorb (moot here, since
        # backward isn't used downstream) -- so no adjustment at all.
        pass
    elif direction_method == "backward":
        # Backward trusted as-is; forward is fully replaced by its
        # antipode.
        gtfs_lf = gtfs_lf.with_columns(
            ((pl.col("shape_direction_backwards") + 180) % 360).alias("shape_direction")
        )
    else:
        if direction_method != "both":
            raise ValueError(f"direction_method must be 'both', 'forward', or 'backward', got {direction_method!r}")
        gtfs_lf = (
            gtfs_lf.with_columns(
                (
                    pl.when(
                        (
                            (
                                pl.col("shape_direction") + 360 - pl.col("shape_direction_backwards")
                            ) % 360
                        )
                        > (
                            (
                                pl.col("shape_direction_backwards") + 360 - pl.col("shape_direction")
                            ) % 360
                        )
                    )
                    .then(
                        -1
                        * (
                            180
                            - (
                                (
                                    pl.col("shape_direction_backwards")
                                    + 360
                                    - pl.col("shape_direction")
                                )
                                % 360
                            )
                        )
                        / 2
                    )
                    .otherwise(
                        (
                            180
                            - (
                                (
                                    pl.col("shape_direction")
                                    + 360
                                    - pl.col("shape_direction_backwards")
                                )
                                % 360
                            )
                        )
                        / 2
                    )
                ).alias("shape_diff")
            )
            .with_columns(
                pl.when(pl.col("shape_diff").is_null() | pl.col("shape_diff").is_nan())
                .then(pl.lit(0))
                .otherwise(pl.col("shape_diff"))
                .alias("shape_diff")
            )
            .with_columns(
                ((pl.col("shape_direction") + 360 + pl.col("shape_diff")) % 360)
                .alias("shape_direction")
            )
            .drop("shape_diff")
        )
    return gtfs_lf


def _assign_sectors(gtfs_lf: pl.LazyFrame, at: str, n_divisions: int, n_sectors: int) -> pl.LazyFrame:
    """Give each row a ``shape_direction_id`` sector around the stop's widest split."""
    # Compute direction split per stop
    gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(pl.all()).collect()
    gtfs_lf = gtfs_lf.with_columns(
        geo_polars.max_separation_angle(gtfs_lf, "shape_direction").alias("shape_split_direction")
    )
    gtfs_lf = gtfs_lf.explode(pl.exclude([at, "shape_split_direction"]))
    gtfs_lf = gtfs_lf.lazy()

    # Offset for even number of divisions
    if n_divisions % 2 == 0:
        gtfs_lf = gtfs_lf.with_columns(pl.col("shape_split_direction") + 90 / n_divisions)

    gtfs_lf = gtfs_lf.with_columns(pl.col("shape_split_direction") % 360)

    # Assign angular bins
    gtfs_lf = (
        gtfs_lf.with_columns(
            (
                (pl.col("shape_direction") - pl.col("shape_split_direction") + 360) % 360
            ).alias("angle")
        )
        .with_columns(
            ((pl.col("angle") * n_sectors / 360).floor().cast(pl.Int32, strict=False))
            .alias("shape_direction_id")
        )
        .drop("angle")
        .collect()
    )

    null_count = gtfs_lf.select(pl.col("shape_direction_id").null_count()).item()

    if null_count > 0:
        warnings.warn(
            f"{null_count} rows have null shape_direction_id and will be dropped",
            RuntimeWarning,
        )

    gtfs_lf = (
        gtfs_lf
        .drop_nulls("shape_direction_id")
        .lazy()
    )
    return gtfs_lf


def _headways_per_sector(gtfs_lf: pl.LazyFrame, at: str, start_sec: int, end_sec: int, n_divisions: int) -> pl.LazyFrame:
    """Compute the headway in seconds per stop and sector."""
    # Compute headway per angular bin
    gtfs_lf = (
        gtfs_lf.sort("stop_sequence", maintain_order=True)
        .group_by([at, "shape_direction_id"], maintain_order=True)
        .agg(
            [
                pl.col("departure_time").sort().alias("departure_times"),
                geo_polars.mean_angle("shape_direction").alias("shape_direction"),
                pl.col("route_id").unique().sort().alias("route_ids"),
                pl.col("shape_id").unique().sort().alias("shape_ids"),
                (
                    (pl.col("departure_time").min() - start_sec)
                    + (end_sec - pl.col("departure_time").max())
                ).alias("initial_headway"),
            ]
        )
    )

    gtfs_lf = gtfs_lf.with_columns(
        [
            (
                (
                    (pl.col("departure_times").list.diff(null_behavior="drop"))
                    .list.eval(pl.element().pow(2))
                    .list.sum()
                    + pl.col("initial_headway") ** 2
                )
                / (end_sec - start_sec)
            ).alias("headway"),
            (pl.col("shape_direction_id") % n_divisions).alias("shape_direction_group_id"),
        ]
    )
    return gtfs_lf


def _combine_sector_headways(how: str, gtfs_lf: pl.LazyFrame, at: str, mix_directions: bool) -> pl.LazyFrame:
    """Combine sector headways per stop as ``how`` asks."""
    # --------------------------------------------------------------
    # HOW-aggregation for shape-direction method (grouped at bottom)
    # --------------------------------------------------------------
    if how == "best":
        gtfs_lf = gtfs_lf.sort("headway", nulls_last=True, maintain_order=True)
        gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(
            [
                pl.col("shape_direction").first(),
                pl.col("shape_ids").first(),
                pl.col("route_ids").first(),
                pl.col("headway").first(),
            ]
        )

    elif how == "add":
        if mix_directions == False:
            # Pick best headway within each directional group
            gtfs_lf = gtfs_lf.sort("headway", nulls_last=True, maintain_order=True)
            gtfs_lf = gtfs_lf.group_by([at, "shape_direction_group_id"], maintain_order=True).agg(
                [
                    pl.col("shape_direction").first(),
                    pl.col("shape_ids").first(),
                    pl.col("route_ids").first(),
                    pl.col("headway").first(),
                ]
            )

        gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(
            [
                (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                pl.col("shape_direction").alias("shape_directions"),
                pl.col("shape_ids").explode().unique().sort().alias("shape_ids"),
                pl.col("route_ids").explode().unique().sort().alias("route_ids"),
            ]
        )
    else:
        gtfs_lf = gtfs_lf.with_columns(
            (pl.col("shape_direction_id") % 2).alias("shape_direction_id")
        )
    return gtfs_lf


class _FeedAnalysisMixinHeadwayMixin:
    """Headway at stops."""

    def _get_headway_at_stops(
        self,
        lf: pl.LazyFrame,
        date: datetime | date | None,
        start_time: datetime | time = time.min,
        end_time: datetime | time = time.max,
        route_types: list[int] | int | str | None = None,
        by: str = "route_id",
        at: str = "parent_station",
        how: str = "all",
        n_divisions: int = 1,
        mix_directions:bool = False,
        direction_method: str = "both",
        frequencies:bool=False,
        in_aoi:bool=True,
        delete_last_stop:bool = True
    ) -> pl.LazyFrame:

        gtfs_lf = _filter_departures(
            self,
            lf,
            date,
            start_time,
            end_time,
            route_types,
            in_aoi,
            frequencies,
            delete_last_stop,
            at,
        )
            
        start_sec = time_parsing.time_to_seconds(start_time)
        end_sec = time_parsing.time_to_seconds(end_time)


        # =====================================================================
        # CASE 1: Group by explicit route/direction (NOT shape-direction method)
        # =====================================================================
        if by != "shape_direction":

            # Collect columns required for grouping
            groupby = list(np.unique([at, by, "direction_id"]))

            # Schema validation
            missing = [col for col in groupby if col not in gtfs_lf.collect_schema().names()]
            if missing:
                raise Exception(f"Missing required columns {missing} in GTFS schema.")

            gtfs_lf = _headways_per_group(gtfs_lf, groupby, start_sec, end_sec)

            gtfs_lf = _combine_route_headways(how, gtfs_lf, at, mix_directions, by)

            gtfs_lf = gtfs_lf.with_columns(
                (pl.col("headway") / 60).alias("headway")
            )

            if by == "route_id":
                if how != "mean": 
                    gtfs_lf = gtfs_lf.rename({"route_ids":"route_id"})
                    gtfs_lf = gtfs_lf.with_columns(
                        pl.col("route_id").list.first().alias("route_id")
                    )
            else: 
                if how != "mean": 
                    gtfs_lf = gtfs_lf.rename({"route_ids":"route_id"})

            return gtfs_lf.collect()

        # =====================================================================
        # CASE 2: Shape-direction method (directional clustering)
        # =====================================================================
        # Number of angular bins (forward + backward)
        n_sectors = n_divisions * 2

        gtfs_lf = _apply_direction_method(direction_method, gtfs_lf)

        gtfs_lf = _assign_sectors(gtfs_lf, at, n_divisions, n_sectors)

        gtfs_lf = _headways_per_sector(gtfs_lf, at, start_sec, end_sec, n_divisions)

        gtfs_lf = _combine_sector_headways(how, gtfs_lf, at, mix_directions)

        gtfs_lf = gtfs_lf.with_columns(
            (pl.col("headway") / 60).alias("headway")
        )
        return gtfs_lf.collect()

    def get_headway_at_stops(
        self,
        date: datetime | date | None,
        start_time: datetime | time = time.min,
        end_time: datetime | time = time.max,
        route_types: list[int] | int | str | None = None,
        by: str = "route_id",
        at: str = "parent_station",
        how: str = "all",
        n_divisions: int = 1,
        mix_directions:bool = False,
        direction_method: str = "both",
    ) -> pl.LazyFrame:
        """Headway at each stop within a time window.

        Args:
            date: Service date.
            start_time: Window start.
            end_time: Window end.
            route_types: Route type filter.
            by: Service grouping: ``"route_id"`` or ``"shape_direction"``.
            at: Stop unit: ``"parent_station"`` or ``"stop_id"``.
            how: ``"all"`` (every group), ``"best"`` (lowest headway) or ``"add"`` (frequencies added).
            n_divisions: Direction bins per half circle with ``by="shape_direction"``.
            mix_directions: With ``how="add"``, add all directions together.
            direction_method: Bearing used: ``"both"`` (mean), ``"forward"`` or ``"backward"``.

        Returns:
            One row per stop (and group) with ``headway`` in minutes: the sum of the squared gaps between departures
            (the time to the first one plus the time after the last one counting as one more gap) divided by the
            length of the window. ``"add"`` combines groups as ``1 / sum(1 / headway)``.

        Raises:
            ValueError: On an unknown ``direction_method``.
        """

        # --------------------
        # Base GTFS filtering
        # --------------------
        gtfs_lf = self.filter(
            date=date,
            start_time=start_time,
            end_time=end_time,
            route_types=route_types,
            in_aoi=True,
            frequencies=False,
            delete_last_stop=True
        )
        gtfs_lf = gtfs_lf.filter(pl.col(at).is_not_null())

        return self._get_headway_at_stops(
            gtfs_lf,
            date = date,
            start_time = start_time,
            end_time=end_time,
            route_types=route_types,
            by=by,
            at=at,
            how=how,
            n_divisions=n_divisions,
            mix_directions=mix_directions,
            direction_method=direction_method,
            frequencies=True,
            in_aoi=False,
            delete_last_stop = False,
        )

    def _frequencies_to_departures_lean(self, gtfs_lf: pl.LazyFrame) -> pl.LazyFrame:
        """Lightweight equivalent of `Feed._frequencies_to_stop_times` that only
        expands `frequencies.txt` rows into individual departure instants,
        without reconstructing the full stop_times column set (trip_id
        renumbering, n_trips, fixed_time bookkeeping, etc.).

        This is used by `get_headway_at_stops_no_expand` to avoid the cost of
        materializing a full per-departure stop_times row for every frequency
        instant just to compute headways, which only need `departure_time`
        (and `arrival_time`, kept in sync for downstream time-range
        re-filtering) per group. The expansion formula (aligned_start /
        int_ranges) is copied verbatim from `_frequencies_to_stop_times` so
        the resulting departure instants are numerically identical.
        """
        gtfs_lf = gtfs_lf.collect()
        frequencies_exist = (self.stop_times.frequencies is not None) and (
            gtfs_lf.select(
                (
                    (~pl.col("start_time").is_null()) & (~pl.col("start_time").is_nan())
                ).any()
            ).item()
        )
        gtfs_lf = gtfs_lf.lazy()

        if not frequencies_exist:
            return gtfs_lf

        gtfs_lf_frequencies = (
            gtfs_lf.filter(
                (~pl.col("start_time").is_null()) & (~pl.col("start_time").is_nan())
            )
            .with_columns(
                (
                    (
                        (
                            pl.col("start_time")
                            - pl.col("departure_time")
                            + pl.col("shape_time_traveled")
                        )
                        / pl.col("headway_secs")
                    ).ceil()
                    * pl.col("headway_secs")
                    + pl.col("departure_time")
                ).alias("aligned_start"),
            )
            .with_columns(
                [
                    pl.int_ranges(
                        pl.col("aligned_start"),
                        pl.col("end_time") + pl.col("shape_time_traveled"),
                        pl.col("headway_secs"),
                    ).alias("new_departure_time")
                ]
            )
            .explode("new_departure_time")
        ).drop("aligned_start")

        gtfs_lf_times = gtfs_lf.filter(
            (pl.col("start_time").is_null()) | (pl.col("start_time").is_nan())
        ).with_columns(pl.col("departure_time").alias("new_departure_time"))

        gtfs_lf = pl.concat([gtfs_lf_frequencies, gtfs_lf_times])

        gtfs_lf = gtfs_lf.with_columns(
            (
                pl.col("arrival_time")
                - pl.col("departure_time")
                + pl.col("new_departure_time")
            ).alias("arrival_time"),
            (pl.col("new_departure_time")).alias("departure_time"),
        ).drop("new_departure_time")

        gtfs_lf = gtfs_lf.with_columns(
            pl.lit(None).alias("start_time"),
            pl.lit(None).alias("end_time"),
            pl.lit(None).alias("headway_secs"),
        )

        return gtfs_lf

    def get_headway_at_stops_no_expand(
        self,
        date: datetime | date | None,
        start_time: datetime | time = time.min,
        end_time: datetime | time = time.max,
        route_types: list[int] | int | str | None = None,
        by: str = "route_id",
        at: str = "parent_station",
        how: str = "all",
        n_divisions: int = 1,
        mix_directions: bool = False,
        direction_method: str = "both",
    ) -> pl.LazyFrame:
        """Same as ``get_headway_at_stops``, expanding only the columns needed for headway.

        Args:
            date: Service date.
            start_time: Window start.
            end_time: Window end.
            route_types: Route type filter.
            by: Service grouping: ``"route_id"`` or ``"shape_direction"``.
            at: Stop unit: ``"parent_station"`` or ``"stop_id"``.
            how: ``"all"`` (every group), ``"best"`` (lowest headway) or ``"add"`` (frequencies added).
            n_divisions: Direction bins per half circle with ``by="shape_direction"``.
            mix_directions: With ``how="add"``, add all directions together.
            direction_method: Bearing used: ``"both"`` (mean), ``"forward"`` or ``"backward"``.

        Returns:
            One row per stop (and group) with ``headway`` in minutes: the sum of the squared gaps between departures
            (the time to the first one plus the time after the last one counting as one more gap) divided by the
            length of the window. ``"add"`` combines groups as ``1 / sum(1 / headway)``.

        Raises:
            ValueError: On an unknown ``direction_method``.
        """
        gtfs_lf = self.filter(
            date=date,
            start_time=start_time,
            end_time=end_time,
            route_types=route_types,
            in_aoi=True,
            frequencies=True,
            delete_last_stop=True,
        )
        gtfs_lf = gtfs_lf.filter(pl.col(at).is_not_null())

        needed_cols = list(
            np.unique(
                [
                    at,
                    by,
                    "direction_id",
                    "route_id",
                    "shape_id",
                    "departure_time",
                    "arrival_time",
                    "start_time",
                    "end_time",
                    "headway_secs",
                    "shape_time_traveled",
                    "shape_direction",
                    "shape_direction_backwards",
                    "stop_sequence",
                    "service_id",
                    "day_offset",
                    "route_type",
                ]
            )
        )
        schema_names = gtfs_lf.collect_schema().names()
        needed_cols = [c for c in needed_cols if c in schema_names]
        gtfs_lf = gtfs_lf.select(needed_cols)

        gtfs_lf = self._frequencies_to_departures_lean(gtfs_lf)

        return self._get_headway_at_stops(
            gtfs_lf,
            date=date,
            start_time=start_time,
            end_time=end_time,
            route_types=route_types,
            by=by,
            at=at,
            how=how,
            n_divisions=n_divisions,
            mix_directions=mix_directions,
            direction_method=direction_method,
            frequencies=True,
            in_aoi=False,
            delete_last_stop=False,
        )
