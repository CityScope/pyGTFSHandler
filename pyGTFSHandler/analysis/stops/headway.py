"""Headway at stops."""
from datetime import datetime, time, date
import polars as pl
import warnings
import numpy as np
from ...utils import time_parsing
from ...utils import geo_polars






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

            # ---- Compute per-route headway ----
            gtfs_lf = (
                gtfs_lf.sort("stop_sequence")
                .group_by(groupby)
                .agg(
                    pl.col("route_id").unique().alias("route_ids"),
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

            # ----------------------------------------------------------
            # HOW-aggregation for route-based method (grouped at bottom)
            # ----------------------------------------------------------
            if how == "best":
                gtfs_lf = gtfs_lf.sort("headway", nulls_last=True)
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
                    gtfs_lf = gtfs_lf.group_by(at,"direction_id").agg(
                        [
                            pl.col("route_ids").flatten().unique().alias("route_ids"),
                            (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                            pl.col("shape_direction").flatten().unique().alias("shape_directions"),
                        ]
                    )
                    gtfs_lf = gtfs_lf.sort("headway", nulls_last=True)
                    gtfs_lf = gtfs_lf.group_by(at, maintain_order=True).agg(
                        [
                            pl.col("route_ids").first(),
                            pl.col("shape_directions").first(),
                            pl.col("direction_id").first(),
                            pl.col("headway").first(),
                        ]
                    )
                else:
                    gtfs_lf = gtfs_lf.group_by(at).agg(
                        [
                            pl.col("route_ids").flatten().unique().alias("route_ids"),
                            (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                            pl.col("shape_direction").flatten().unique().alias("shape_directions"),
                            pl.col("direction_id")
                                .flatten()
                                .unique()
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

        # Force forward/backward exactly 180 degrees apart before clustering
        # -- only `shape_direction` (forward) is ever used downstream here
        # (the widest-gap split and every sector assignment work off it
        # alone), so `direction_method` only needs to decide what
        # `shape_direction` itself becomes; there's no separate output
        # column for backward to keep in sync, unlike
        # `models.shapes._reconcile_fwd_bwd` (which this mirrors
        # conceptually, for `direction_method="both"`).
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

        # Compute direction split per stop
        gtfs_lf = gtfs_lf.group_by(at).agg(pl.all()).collect()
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

        # Compute headway per angular bin
        gtfs_lf = (
            gtfs_lf.sort("stop_sequence")
            .group_by([at, "shape_direction_id"])
            .agg(
                [
                    pl.col("departure_time").sort().alias("departure_times"),
                    geo_polars.mean_angle("shape_direction").alias("shape_direction"),
                    pl.col("route_id").unique().alias("route_ids"),
                    pl.col("shape_id").unique().alias("shape_ids"),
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

        # --------------------------------------------------------------
        # HOW-aggregation for shape-direction method (grouped at bottom)
        # --------------------------------------------------------------
        if how == "best":
            gtfs_lf = gtfs_lf.sort("headway", nulls_last=True)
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
                gtfs_lf = gtfs_lf.sort("headway", nulls_last=True)
                gtfs_lf = gtfs_lf.group_by([at, "shape_direction_group_id"], maintain_order=True).agg(
                    [
                        pl.col("shape_direction").first(),
                        pl.col("shape_ids").first(),
                        pl.col("route_ids").first(),
                        pl.col("headway").first(),
                    ]
                )

            gtfs_lf = gtfs_lf.group_by(at).agg(
                [
                    (1 / (1 / pl.col("headway")).sum()).alias("headway"),
                    pl.col("shape_direction").alias("shape_directions"),
                    pl.col("shape_ids").flatten().unique().alias("shape_ids"),
                    pl.col("route_ids").flatten().unique().alias("route_ids"),
                ]
            )
        else:
            gtfs_lf = gtfs_lf.with_columns(
                (pl.col("shape_direction_id") % 2).alias("shape_direction_id")
            )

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
        """
        Compute the mean headway (service headway) within a time window.

        Headway is computed using the harmonic mean of inter-departure headways.
        Data may be aggregated by route or by directional clusters.

        Args:
            date (datetime | date): Date for filtering service.
            start_time (datetime | time, default time.min): Start of the analysis window.
            end_time (datetime | time, default time.max): End of the analysis window.
            route_types (list[int] | int | str | None): Filter by GTFS route types.
            by (str, {"route_id", "shape_direction"}): Determines how services are grouped before headway computation.
            at (str, {"parent_station", "stop_id"}): Spatial unit for the headway calculation.
            how ({"all", "best", "mean"}): Post-aggregation method:
                - "all": return all route/direction combinations
                - "best": pick the service with smallest headway
                - "add": harmonic mean of all service headways together (route headways are added together)
            n_divisions (int, default 1): Number of directional bins when using `shape_direction`.
            mix_directions (bool, default False): For how 'mean' mix outbound and inbound directions of same route as different routes
            direction_method ({"both", "forward", "backward"}, default "both"): Only used when `by="shape_direction"`: how the forward/backward
                bearing pair at each stop is reconciled before clustering.
                "both" splits the correction evenly between forward and
                backward (the default); "forward" trusts the forward bearing
                as-is; "backward" trusts the backward bearing as-is and
                replaces forward with its antipode. See
                `models.shapes._reconcile_fwd_bwd` for the equivalent used by
                `direction_id` assignment.

        Returns:
            pl.LazyFrame: A lazy frame containing headway metrics.

        Raises:
            ValueError: If unsupported combination of parameters is passed."""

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
        """Equivalent to `get_headway_at_stops`, but avoids materializing a
        full per-departure stop_times row (via `Feed._frequencies_to_stop_times`)
        for every scheduled frequency-based departure.

        Instead of expanding `frequencies.txt` rows into complete stop_times
        rows carrying every GTFS column, this projects down to only the
        columns needed for the headway computation *before* expanding, then
        performs the same closed-form (`aligned_start` + `int_ranges`)
        per-row departure-instant generation used internally by the
        expansion-based path. The two paths are expected to produce
        numerically identical headway results.

        See `get_headway_at_stops` for parameter documentation.

        Args:
            date: Service date.
            start_time: Start of the analysis window.
            end_time: End of the analysis window.
            route_types: Optional route type filter.
            by: How services are grouped before the headway: ``"route_id"`` or ``"shape_direction"``.
            at: Stop unit: ``"parent_station"`` or ``"stop_id"``.
            how: ``"all"`` (every route / direction), ``"best"`` (smallest headway) or ``"add"`` (routes combined).
            n_divisions: Number of direction bins with ``by="shape_direction"``.
            mix_directions: Treat the two directions of a route as different routes.
            direction_method: How forward / backward bearings are reconciled: ``"both"``, ``"forward"`` or ``"backward"``.

        Returns:
            A lazy frame with the headway per stop (and route / direction).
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
