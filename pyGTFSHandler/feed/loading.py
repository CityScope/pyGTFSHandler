"""Loading the tables of a feed."""
from __future__ import annotations

from ..models import StopTimes, Stops, Trips, Calendar, Routes, Shapes
from ..utils import gtfs_checker
from ..utils import io
from pathlib import Path
from datetime import datetime, time, date
from typing import Optional, Union, List
import geopandas as gpd
import polars as pl
import warnings

from ..errors import NoServiceError
from .base import SECS_PER_DAY




def _resolve_gtfs_dirs(gtfs_dirs: Union[List[Union[str, Path]], str, Path]) -> list[Path]:
    """Unzip files, check folders and drop repeated paths."""
    # --- 1. Initialization and Validation ---
    if not isinstance(gtfs_dirs, list):
        gtfs_dirs = [gtfs_dirs]

    gtfs_dir: List[Path] = [Path(p) for p in gtfs_dirs]

    for i in range(len(gtfs_dir)):
        if gtfs_dir[i].is_file():
            orig_file = gtfs_dir[i]
            gtfs_dir[i] = Path(io.unzip(gtfs_dir[i],delete=False))
            warnings.warn(f"Extracting {orig_file} to {gtfs_dir[i]}")

        if not gtfs_dir[i].is_dir():
            raise ValueError(f"{gtfs_dir[i]} is not a valid directory.")

    # Loading the exact same resolved directory twice (e.g. the caller
    # passed a duplicate path, or two different-looking paths that
    # resolve to the same place via symlinks/relative segments) must be
    # idempotent, not duplicate every stop/trip/route -- each source
    # directory should only ever be read once.
    seen_resolved_paths: set = set()
    deduplicated_gtfs_dir: List[Path] = []
    for directory in gtfs_dir:
        resolved = directory.resolve()
        if resolved in seen_resolved_paths:
            warnings.warn(f"{directory} was passed more than once; loading it only once.")
            continue
        seen_resolved_paths.add(resolved)
        deduplicated_gtfs_dir.append(directory)
    gtfs_dir = deduplicated_gtfs_dir
    return gtfs_dir


def _drop_conflicting_trips(stops: Stops, gtfs_dir: list[Path], check_files: bool, min_file_id: int, collision_registry: dict, trip_ids: Optional[List[str]]) -> list[str] | None:
    """Remove trips touching stop ids that conflict between feeds."""
    # Trips touching a stop_id that was ambiguous (same id, different
    # parent stations) are excluded entirely.
    conflicting_stop_ids = getattr(stops, "conflicting_stop_ids", None) or []
    if conflicting_stop_ids:
        bad_trips = set(io.trip_ids_touching_stops(
            gtfs_dir, conflicting_stop_ids, check_files=check_files,
            min_file_id=min_file_id, collision_registry=collision_registry,
        ))
        if bad_trips:
            if trip_ids:
                trip_ids = [t for t in trip_ids if t not in bad_trips]
            else:
                all_trips = io.trip_ids_touching_stops(
                    gtfs_dir, stops.lf.select("stop_id").collect()["stop_id"].to_list(),
                    check_files=check_files, min_file_id=min_file_id,
                    collision_registry=collision_registry,
                )
                trip_ids = [t for t in all_trips if t not in bad_trips]
    return trip_ids


def _restrict_ids_to_aoi(
    aoi: Optional[Union[gpd.GeoDataFrame, gpd.GeoSeries]],
    stops: Stops,
    gtfs_dir: list[Path],
    check_files: bool,
    min_file_id: int,
    collision_registry: dict,
    trip_ids: Optional[List[str]],
    service_ids: Optional[List[str]],
    route_ids: Optional[List[str]],
) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    """Narrow trip, service and route ids to the trips touching the AOI stops."""
    # When an AOI narrowed the stop set, cheaply pre-scan stop_times.txt
    # (just trip_id + stop_id, not the full row) to find which trips
    # actually touch an AOI stop, and intersect that into `trip_ids`
    # *before* `Trips.load`/`StopTimes.load` run -- both already accept
    # a `trip_ids` filter applied at read time (see
    # `io.trip_ids_touching_stops`'s docstring for why this matters: on
    # a multi-feed, wide-area GTFS set that also includes nationwide
    # operators whose stop_times are >99% outside this AOI, skipping
    # this pre-filter means fully loading/normalizing/sequence-
    # correcting every irrelevant trip before ever discarding it).
    # Every trip kept still has its COMPLETE stop sequence loaded (this
    # only prunes whole trips, not individual rows within a kept trip),
    # so downstream time-interpolation/sequence-correction keeps full
    # context -- identical to the row-level `stop_ids` filter
    # `StopTimes.load` already applies later, just earlier and at
    # trip granularity so the expensive per-row work never runs on
    # trips that don't matter here at all.
    if (aoi is not None) and (stops.stop_ids is not None) and (len(stops.stop_ids) > 0):
        aoi_trip_ids = io.trip_ids_touching_stops(
            gtfs_dir, stops.stop_ids, check_files=check_files,
            min_file_id=min_file_id, collision_registry=collision_registry,
        )
        if trip_ids:
            aoi_trip_ids = [t for t in aoi_trip_ids if t in set(trip_ids)]
        trip_ids = aoi_trip_ids
        if len(trip_ids) == 0:
            raise NoServiceError("No trips found inside your aoi")

        # One more hop down the same cascade: now that `trip_ids` is
        # AOI-restricted, cheaply pre-scan trips.txt (just trip_id +
        # service_id + route_id, not the full row) to find which
        # service_ids/route_ids those trips actually reference, and
        # intersect that into `service_ids`/`route_ids` *before*
        # `Calendar.load`/`Routes.load` run below -- both already
        # accept an id filter applied at read time. Without this, a
        # multi-feed wide-area GTFS set (e.g. one that also includes a
        # nationwide Amtrak/Flixbus feed) fully reads and joins every
        # operator's calendar.txt/calendar_dates.txt and routes.txt
        # rows before ever discarding the ones that don't matter to
        # this AOI at all (see `io.service_and_route_ids_for_trips`'s
        # docstring).
        aoi_service_ids, aoi_route_ids = io.service_and_route_ids_for_trips(
            gtfs_dir, trip_ids, check_files=check_files,
            min_file_id=min_file_id, collision_registry=collision_registry,
        )
        # Empty here (rather than a genuine "AOI trips use zero
        # services/routes", which can't happen -- `trip_ids` is
        # non-empty and every one of its trips.txt rows should carry
        # both fields) means the column wasn't found at all (e.g. a
        # malformed feed missing `service_id`/`route_id` from
        # trips.txt) -- leave the corresponding filter untouched
        # rather than turning it into a spurious "nothing matches"
        # empty allow-list.
        if aoi_service_ids:
            if service_ids:
                aoi_service_ids = [s for s in aoi_service_ids if s in set(service_ids)]
            service_ids = aoi_service_ids
        if aoi_route_ids:
            if route_ids:
                aoi_route_ids = [r for r in aoi_route_ids if r in set(route_ids)]
            route_ids = aoi_route_ids
    return trip_ids, service_ids, route_ids


def _normalize_route_types(route_types: Optional[list[int] | list[str] | int | str]) -> list | None:
    """Normalise the route type filter to a list, or None for all."""
    if (route_types == 'all') or (route_types is None) or ('all' in route_types) or (None in route_types):
        route_types = None 

    if route_types is not None:
        if isinstance(route_types, list):
            route_types = [gtfs_checker.normalize_route_type(i) for i in route_types]
        else:
            route_types = [gtfs_checker.normalize_route_type(route_types)]
    return route_types


def _join_frequencies_and_trips(stop_times: StopTimes, lf: pl.LazyFrame, trips: Trips, trip_shape_ids_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add frequency windows, trip columns and shape ids."""
    # Join with frequency data if it exists.
    if stop_times.frequencies is not None:
        lf = (
            lf.join(
                stop_times.frequencies.select(
                    [
                        "trip_id",
                        "start_time",
                        "end_time",
                        "headway_secs",
                        "next_day",
                        "n_trips",
                    ]
                ),
                on="trip_id",
                how="left",
            )
            .with_columns(
                [
                    # Combine the `next_day` column from stop_times and frequencies.
                    pl.col("next_day_right")
                    .fill_null(pl.col("next_day"))
                    .alias("next_day"),
                    # Trips not from frequencies have 1 trip.
                    pl.col("n_trips").fill_null(1),
                ]
            )
            .drop(["next_day_right"])
        )
    else:
        # If no frequencies file, all trips are individual trips.
        lf = lf.with_columns(pl.lit(1, dtype=pl.UInt32).alias("n_trips"))

    # Merge with trips, stops, routes, and shapes data to create the full view.
    lf = lf.join(
        trips.lf.select(
            ["trip_id", "service_id", "route_id", "direction_id", "stop_pattern_id"]
        ),
        on="trip_id",
        how="left",
    )
    lf = lf.join(
        trip_shape_ids_lf.select(["trip_ids", "shape_id"])
        .explode("trip_ids")
        .rename({"trip_ids": "trip_id"}),
        on="trip_id",
        how="left",
    )
    return lf


def _join_parent_stations(lf: pl.LazyFrame, stops: Stops) -> pl.LazyFrame:
    """Add parent stations, blanking consecutive repeats within a trip."""
    lf = lf.join(
        stops.lf.select(["stop_id", "parent_station"]),
        on=["stop_id"],
        how="left",
    ).with_columns(
        pl.when(
            pl.col("parent_station").is_null()
        ).then(
            pl.col("stop_id")
        ).otherwise(
            pl.col("parent_station")
        ).alias("parent_station")
    )
    # Ensure that every trip does not stop twice at the parent_station

    # Sort by trip_id and stop_sequence
    lf = lf.sort(
        ["trip_id", "service_id", "route_id", "shape_id", "stop_sequence"]
    )

    # Create a new column with shifted parent_station per trip_id group
    lf = lf.with_columns(
        [
            pl.col("parent_station")
            .shift(1)
            .over("trip_id")
            .alias("prev_parent_station")
        ]
    )

    # Replace duplicate consecutive parent_station with None
    lf = lf.with_columns(
        [
            pl.when(pl.col("parent_station") == pl.col("prev_parent_station"))
            .then(None)
            .otherwise(pl.col("parent_station"))
            .alias("parent_station")
        ]
    )

    # Drop helper column if you don't want to keep it
    lf = lf.drop("prev_parent_station")
    return lf


def _join_routes_and_shapes(routes: Optional[Routes], lf: pl.LazyFrame, shapes: Shapes) -> pl.LazyFrame:
    """Add route type and shape distance and direction columns."""
    if routes.lf is not None:
        lf = lf.join(
            routes.lf.select(["route_id", "route_type"]),
            on=["route_id"],
            how="left",
        )
        lf = lf.with_columns(
            pl.when(
                pl.col("route_id").is_null()
            ).then(
                pl.col("trip_id")
            ).otherwise(
                pl.col("route_id")
            ).alias("route_id")
        )
    else:
        lf = lf.with_columns(
            pl.col("route_id").alias("trip_id"),
            pl.lit(-1).alias("route_type")
        )

    lf = lf.with_columns(
        pl.col("route_type").fill_null(-1)
    )

    lf = lf.join(
        shapes.stop_shapes.select(
            [
                "shape_id",
                "stop_id",
                "stop_sequence",
                "shape_dist_traveled",
                "shape_total_distance",
                "shape_direction",
                "shape_direction_backwards",
            ]
        # A shape used by several routes has one row per route here; joining them all would repeat the stop times.
        ).unique(maintain_order=True),
        on=["stop_id", "shape_id", "stop_sequence"],
        how="left",
    )
    return lf


def _interpolate_departure_times(stop_times: StopTimes) -> StopTimes:
    """Fill missing departure times by distance fraction."""
    # Apply linear interpolation for rows where departure_time is null.
    stop_times = stop_times.with_columns(
        [
            pl.when(
                pl.col("departure_time").is_null()
                | pl.col("departure_time").is_nan()
            )
            .then(
                # Handle midnight crossing case (backward time is smaller than forward time)
                pl.when(pl.col("dep_time_bwd") < pl.col("dep_time_fwd"))
                .then(
                    pl.col("dep_time_fwd")
                    + pl.col("_interp_fraction")
                    * (
                        (pl.col("dep_time_bwd") + SECS_PER_DAY)
                        - pl.col("dep_time_fwd")
                    )  # Add 24h to backward time
                )
                .otherwise(
                    pl.col("dep_time_fwd")
                    + pl.col("_interp_fraction")
                    * (pl.col("dep_time_bwd") - pl.col("dep_time_fwd"))
                )
            )
            .otherwise(pl.col("departure_time"))
            .alias(
                "departure_time"
            )  # Overwrite departure_time with interpolated value
        ]
    )
    return stop_times


def _wrap_fixed_times(stop_times: StopTimes) -> StopTimes:
    """Cast to whole seconds, wrap at 24 h and drop helper columns."""
    # Defensive fallback: the `dist_bwd == dist_fwd` guard above removes
    # the known division-by-zero source of `inf`, but treat any
    # remaining `inf`/`-inf` (e.g. from other, unanticipated edge cases
    # in messy source feeds) the same way a plain null time is already
    # handled elsewhere in this pipeline, rather than letting it crash
    # the cast to Int64 below.
    stop_times = stop_times.with_columns(
        pl.when(pl.col("departure_time").is_infinite())
        .then(None)
        .otherwise(pl.col("departure_time"))
        .alias("departure_time"),
        pl.when(pl.col("arrival_time").is_infinite())
        .then(None)
        .otherwise(pl.col("arrival_time"))
        .alias("arrival_time"),
    )

    stop_times = stop_times.with_columns(
        pl.col("departure_time").round(0).cast(int).alias("departure_time"),
        pl.col("arrival_time").round(0).cast(int).alias("arrival_time"),
    )

    # The midnight-crossing branch above (`dep_time_bwd < dep_time_fwd`)
    # computes the interpolated value in an absolute-seconds space (by
    # adding a full day to `dep_time_bwd`), which can land at or past
    # `SECS_PER_DAY` -- fold it back into the 0-24h `time_of_day`
    # convention that `departure_time`/`arrival_time` use everywhere
    # else. `day_offset` itself needs no change: it was already resolved
    # correctly by `StopTimes.__normalize_times`'s coarse first pass, and
    # this refinement only moves the time-of-day within the same day.
    stop_times = stop_times.with_columns(
        (pl.col("departure_time") % SECS_PER_DAY).alias("departure_time"),
        (pl.col("arrival_time") % SECS_PER_DAY).alias("arrival_time"),
    ).with_columns(
        pl.when(pl.col("fixed_time"))
        .then(pl.col("departure_time"))
        .otherwise(pl.col("time_of_day"))
        .alias("time_of_day")
    )

    stop_times = stop_times.with_columns(
        [
            pl.when(pl.col("fixed_time"))
            .then(pl.col("departure_time"))
            .otherwise(pl.col("arrival_time"))
            .alias("arrival_time")
        ]
    )

    # Clean up temporary helper columns.
    stop_times = stop_times.drop(
        [
            "dep_time_fwd",
            "dep_time_bwd",
            "dist_fwd",
            "dist_bwd",
            "shape_dist_traveled_copy",
        ]
    )
    return stop_times


def _load_calendar_and_routes(
    gtfs_dir: list[Path],
    start_date: Optional[datetime | date],
    end_date: Optional[datetime | date],
    date_type: Optional[list[str] | str],
    service_ids: Optional[List[str]],
    stops: Stops,
    check_files: bool,
    min_file_id: int,
    collision_registry: dict,
    route_types: Optional[list[int] | list[str] | int | str],
    route_ids: Optional[List[str]],
) -> tuple[Calendar, Routes | None]:
    """Load calendar and routes under the filters; raise if either is empty."""
    calendar = Calendar()
    calendar.load(
        gtfs_dir,
        start_date=start_date,
        end_date=end_date,
        date_type=date_type,
        service_ids=service_ids,
        lon=stops.mean_lon,
        lat=stops.mean_lat,
        check_files=check_files,
        min_file_id=min_file_id,
        collision_registry=collision_registry,
    )

    route_types = _normalize_route_types(route_types)

    routes = Routes()
    routes.load(
        gtfs_dir, route_ids=route_ids, route_types=route_types, check_files=check_files, min_file_id=min_file_id,
        collision_registry=collision_registry,
    )

    if (routes.route_ids is not None) and (len(routes.route_ids) == 0):
        raise Exception(f"No routes found with filter {route_types}")

    if (calendar.service_ids is not None) and (len(calendar.service_ids) == 0):
        raise NoServiceError(f"No trips found in time range {start_date} - {end_date}")
    return calendar, routes


def _load_trips_and_stop_times(
    gtfs_dir: list[Path],
    calendar: Calendar,
    trip_ids: Optional[List[str]],
    routes: Optional[Routes],
    check_files: bool,
    min_file_id: int,
    collision_registry: dict,
    error_msg: str,
    start_time: Optional[datetime | time],
    end_time: Optional[datetime | time],
    stops: Stops,
) -> tuple[Trips, StopTimes]:
    """Load trips and their stop times; raise if none remain."""
    trips = Trips()
    trips.load(
        gtfs_dir,
        service_ids=calendar.service_ids,
        trip_ids=trip_ids,
        route_ids=routes.route_ids,
        check_files=check_files,
        min_file_id=min_file_id,
        collision_registry=collision_registry,
    )

    if (trips.trip_ids is not None) and (len(trips.trip_ids) == 0):
        raise Exception(error_msg)


    stop_times = StopTimes()
    stop_times.load(
        gtfs_dir,
        trips=trips.lf,
        start_time=start_time,
        end_time=end_time,
        stop_ids=stops.stop_ids,
        trip_ids=trips.trip_ids,
        check_files=check_files,
        min_file_id=min_file_id,
        collision_registry=collision_registry,
    )

    if stop_times.lf.select(pl.len()).collect().item() == 0:
        raise Exception(error_msg)

    trips.lf = stop_times.trips_lf
    return trips, stop_times


def _no_trips_message(route_types: Optional[list[int] | list[str] | int | str], start_date: Optional[datetime | date], end_date: Optional[datetime | date], aoi: Optional[Union[gpd.GeoDataFrame, gpd.GeoSeries]]) -> str:
    """Error text listing the active filters."""
    route_types_print = f"route types {route_types}" if route_types is not None else ""
    time_range_print = (
        f"time range {start_date} - {end_date}"
        if (start_date is not None or end_date is not None)
        else ""
    )
    aoi_print = f"aoi {aoi.geometry.union_all()}" if aoi is not None else ""
    error_msg = f"No trips with your id filters and filters {route_types_print} {time_range_print} {aoi_print}".strip()
    return error_msg


def _load_stops(gtfs_dir: list[Path], aoi: Optional[Union[gpd.GeoDataFrame, gpd.GeoSeries]], stop_group_distance: float, stop_ids: Optional[List[str]], check_files: bool, min_file_id: int, collision_registry: dict) -> Stops:
    """Load the stops; raise if the area leaves none."""
    stops = Stops()
    stops.load(
        gtfs_dir,
        aoi=aoi,
        stop_group_distance=stop_group_distance,
        stop_ids=stop_ids,
        check_files=check_files,
        min_file_id=min_file_id,
        collision_registry=collision_registry,
    )

    if (stops.stop_ids is not None) and (len(stops.stop_ids) == 0):
        raise Exception(f"No stops found inside your aoi")
    return stops


class _FeedLoadingMixin:
    """Loading the tables of a feed and building the lazy frames."""

    def load(
        self,
        gtfs_dirs: Union[List[Union[str, Path]], str, Path],
        aoi: Optional[Union[gpd.GeoDataFrame, gpd.GeoSeries]] = None,
        stop_group_distance: float = 0,
        start_date: Optional[datetime | date] = None,
        end_date: Optional[datetime | date] = None,
        date_type: Optional[list[str] | str] = None,
        start_time: Optional[datetime | time] = None,
        end_time: Optional[datetime | time] = None,
        route_types: Optional[list[int] | list[str] | int | str] = None,
        service_ids: Optional[List[str]] = None,
        trip_ids: Optional[List[str]] = None,
        stop_ids: Optional[List[str]] = None,
        route_ids: Optional[List[str]] = None,
        check_files:bool=True,
        min_file_id:int=0
    ) -> tuple:
        """Load and filter every GTFS table.

        Arguments are those of ``Feed``; see ``Feed.__init__``.

        Returns:
            ``(calendar, routes, gtfs_dir, stop_times, stops, trips)``.

        Raises:
            ValueError: If a path is not a folder or zip.
            Exception: If the filters leave nothing.
        """
        gtfs_dir = _resolve_gtfs_dirs(gtfs_dirs)

        # --- 2. Load Individual GTFS Components with Filtering ---
        # The loading is done in a logical order to allow for cascading filters.
        # e.g., Calendar is loaded first, and its service_ids are used to filter Trips.

        # Which id values collide between folders, computed once so that every
        # table suffixes the same ones.
        collision_registry = io.compute_collision_registry(gtfs_dir, min_file_id=min_file_id, check_files=check_files)
        self.collision_registry = collision_registry

        error_msg = _no_trips_message(route_types, start_date, end_date, aoi)

        stops = _load_stops(
            gtfs_dir,
            aoi,
            stop_group_distance,
            stop_ids,
            check_files,
            min_file_id,
            collision_registry,
        )

        trip_ids = _drop_conflicting_trips(stops, gtfs_dir, check_files, min_file_id, collision_registry, trip_ids)

        trip_ids, service_ids, route_ids = _restrict_ids_to_aoi(
            aoi,
            stops,
            gtfs_dir,
            check_files,
            min_file_id,
            collision_registry,
            trip_ids,
            service_ids,
            route_ids,
        )

        calendar, routes = _load_calendar_and_routes(
            gtfs_dir,
            start_date,
            end_date,
            date_type,
            service_ids,
            stops,
            check_files,
            min_file_id,
            collision_registry,
            route_types,
            route_ids,
        )

        trips, stop_times = _load_trips_and_stop_times(
            gtfs_dir,
            calendar,
            trip_ids,
            routes,
            check_files,
            min_file_id,
            collision_registry,
            error_msg,
            start_time,
            end_time,
            stops,
        )

        # Reload stops_lf so that at least in the lf the next stop of bordering trips is loaded

        self.stop_ids_in_aoi = (
            stops.lf.select(pl.col("stop_id").unique())
            .collect()
            .to_series()
            .to_list()
        )
        stops.reload_stops_lf(gtfs_dir, stop_times.lf.select("stop_id"), collision_registry=collision_registry)

        # --- 3. Integrate Generated Trips from Frequencies ---
        # If StopTimes generated new trips from frequencies.txt, we need to add them
        # to the main trips table.

        return calendar, routes, gtfs_dir, stop_times, stops, trips

    def load_shapes(
        self, stops: Stops, stop_times: StopTimes, trips: Trips, gtfs_dir: list[Path], use_real_shapes: bool = True, collision_registry: dict | None = None,
        aoi: Optional[Union[gpd.GeoDataFrame, gpd.GeoSeries]] = None,
    ) -> tuple:
        """Builds `self.shapes`/`self.trip_shape_ids_lf`.

        Args:
            use_real_shapes: When `True` (default), real polyline geometry
                is read from `shapes.txt` (if present) and each synthetic
                shape's stops are inserted into it at their nearest-segment
                position (see `Shapes._insert_stops_into_real_shapes`).
                When `False`, `shapes.txt` is never read and every shape is
                just a straight line stop-to-stop -- skips the real-geometry
                matching entirely, which is the most expensive part of
                loading a feed with a large `shapes.txt` (e.g. detailed
                rail/metro polylines), for callers who don't need real
                geometry and want faster loads.
            aoi: Optional Area of Interest, the same one passed into
                `self.load(...)` -- forwarded to `Shapes.load` so raw
                `shapes.txt` polylines entirely outside it are dropped
                before the rest of the pipeline runs (see
                `Shapes._read_shapes_file`). `None` skips this pre-filter.
        """
        # --- 4. Load Shapes and Perform Advanced Time Interpolation ---
        trip_shape_ids_lf: pl.LazyFrame = (
            stop_times.generate_shape_ids().collect().lazy()
        )

        # The synthetic `shape_id` generated above groups trips purely by
        # identical stop sequence + travel time -- it has no relationship to
        # the real `shape_id` a feed's `trips.txt` may reference (which is
        # what `shapes.txt`'s actual polyline points are keyed by). Look up,
        # for each synthetic group, which real `shape_id` its member trips
        # actually use (if any and if consistent), so `Shapes` can fetch the
        # real geometry for that group instead of always falling back to a
        # straight line between stops.
        trip_to_real_shape_id = trips.lf.select("trip_id", "shape_id").rename(
            {"shape_id": "real_shape_id"}
        )
        real_shape_id_per_group = (
            trip_shape_ids_lf.select(["shape_id", "trip_ids"])
            .explode("trip_ids")
            .rename({"trip_ids": "trip_id"})
            .join(trip_to_real_shape_id, on="trip_id", how="left")
            .filter(pl.col("real_shape_id").is_not_null() & (pl.col("real_shape_id") != ""))
            .group_by("shape_id")
            # `.mode()` can return more than one value when two or more
            # `real_shape_id`s are tied for most-frequent within a
            # synthetic group, in whatever order polars' internal
            # (randomized-per-process) hashing happens to produce them --
            # `.first()` alone would then pick a different winner on every
            # run, attaching a different real geometry (and so a different
            # bearing at each stop) to the same
            # synthetic shape from run to run on identical input. Sorting
            # first makes the tie-break deterministic (alphabetically
            # smallest `real_shape_id` wins ties).
            .agg(pl.col("real_shape_id").mode().sort().first().alias("real_shape_id"))
        )
        trip_shape_ids_lf = trip_shape_ids_lf.join(real_shape_id_per_group, on="shape_id", how="left")

        shapes = Shapes()
        shapes_path = gtfs_dir if use_real_shapes else None
        shapes.load(
            shapes_path, trip_shape_ids_lf, stops.lf, check_files=False, min_file_id=0,
            collision_registry=collision_registry, aoi=aoi,
        )
        return shapes, trip_shape_ids_lf
    
    def build_lf(
        self,
        calendar: Calendar,
        routes: Optional[Routes],
        shapes: Shapes,
        stop_times: StopTimes,
        stops: Stops,
        trips: Trips,
        trip_shape_ids_lf: pl.LazyFrame,
    ) -> pl.LazyFrame:
        """Join the loaded tables into one row per (trip, stop time).

        Args:
            calendar: Loaded calendar.
            routes: Loaded routes, or None.
            shapes: Loaded shapes.
            stop_times: Loaded stop times.
            stops: Loaded stops.
            trips: Loaded trips.
            trip_shape_ids_lf: ``shape_id`` to ``trip_ids``, from ``load_shapes``.

        Returns:
            The joined lazy frame, with null times interpolated and an ``isin_aoi`` flag.
        """
        # --- 5. Build the Main Integrated LazyFrame (`lf`) ---
        # Start with the core stop_times data.
        lf: pl.LazyFrame = stop_times.lf.select(
            [
                "trip_id",
                "stop_id",
                "departure_time",
                "arrival_time",
                "stop_sequence",
                "shape_time_traveled",
                "shape_total_travel_time",
                "next_day",
                "day_offset",
                "time_of_day",
                "fixed_time",  # Keep this flag for advanced interpolation
                "gtfs_name",
                "file_id",
            ]
        )

        lf = _join_frequencies_and_trips(stop_times, lf, trips, trip_shape_ids_lf)

        lf = _join_parent_stations(lf, stops)

        lf = _join_routes_and_shapes(routes, lf, shapes)

        # --- Perform Final Data Cleaning and Transformation ---
        # If any times were fixed with the simple method, run the advanced,
        # shape-based interpolation now that shape_dist_traveled is available.
        if stop_times.fixed_times:
            lf = self._fix_null_times(lf)

        lf = lf.drop("fixed_time")

        # `service_id` stays as written; a stop time's date is `service_date +
        # day_offset`, resolved at query time.
        lf = lf.drop("next_day")

        lf = lf.unique()

        lf = lf.join(
            stops.lf.select(["stop_id"]),
            on="stop_id",
            how="left"
        )

        lf = lf.join(
            stops.lf.select(["stop_id"]),
            on="stop_id",
            how="left"
        )
        stop_ids_in_aoi_lf = pl.LazyFrame({'stop_id': self.stop_ids_in_aoi}).with_columns(pl.lit(True).alias("isin_aoi"))
        lf = lf.join(stop_ids_in_aoi_lf, on='stop_id', how="left")
        lf = lf.with_columns(pl.col("isin_aoi").fill_null(False))
        # Joins and unique() give no fixed row order; one row per trip, stop and frequency window.
        window = ["start_time"] if "start_time" in lf.collect_schema().names() else []
        lf = lf.sort(["trip_id", "stop_sequence", "stop_id", *window, "departure_time"])

        return lf

    def _fix_null_times(self, stop_times: pl.LazyFrame) -> pl.LazyFrame:
        """
        Performs advanced, shape-based interpolation for missing stop times.

        This method uses linear interpolation based on `shape_dist_traveled` to
        estimate missing `departure_time` values for stops between two stops
        with known times. It correctly handles trips that cross midnight.

        Args:
            stop_times (pl.LazyFrame): The LazyFrame of stop times, which must
                                       include `shape_dist_traveled`.

        Returns:
            pl.LazyFrame: A LazyFrame with null times interpolated.
        """
        stop_times = stop_times.sort("trip_id", "stop_sequence")

        # Temporarily nullify times that were fixed with the simple forward-fill,
        # so they can be re-interpolated more accurately.
        stop_times = stop_times.with_columns(
            [
                pl.when(pl.col("fixed_time"))
                .then(None)
                .otherwise(pl.col("departure_time"))
                .alias("departure_time"),
                pl.when(pl.col("fixed_time"))
                .then(None)
                .otherwise(pl.col("shape_dist_traveled"))
                .alias("shape_dist_traveled_copy"),
            ]
        )

        # Create context columns: the next and previous known time/distance points.
        stop_times = stop_times.with_columns(
            [
                pl.col("departure_time")
                .forward_fill()
                .over("trip_id")
                .alias("dep_time_fwd"),
                pl.col("shape_dist_traveled_copy")
                .forward_fill()
                .over("trip_id")
                .alias("dist_fwd"),
                pl.col("departure_time")
                .backward_fill()
                .over("trip_id")
                .alias("dep_time_bwd"),
                pl.col("shape_dist_traveled_copy")
                .backward_fill()
                .over("trip_id")
                .alias("dist_bwd"),
            ]
        )

        # `dist_fwd`/`dist_bwd` are the nearest known-time stops'
        # `shape_dist_traveled` on either side of a gap. When they're equal
        # (e.g. duplicate/stalled `shape_dist_traveled` values in the source
        # data, or a shape with no distance info at all so both sides
        # forward/backward-fill to the same value), dividing by
        # `dist_bwd - dist_fwd` below would divide by zero, producing
        # `inf`/`nan` instead of a real interpolated fraction -- which later
        # crashes the `.round().cast(Int64)` step downstream. Fall back to
        # the midpoint fraction (0.5) in that case: there's no distance
        # information to interpolate on, so splitting the gap evenly between
        # the two known times is the best available estimate.
        stop_times = stop_times.with_columns(
            pl.when(pl.col("dist_bwd") == pl.col("dist_fwd"))
            .then(pl.lit(0.5))
            .otherwise(
                (pl.col("shape_dist_traveled") - pl.col("dist_fwd"))
                / (pl.col("dist_bwd") - pl.col("dist_fwd"))
            )
            .alias("_interp_fraction")
        )

        stop_times = _interpolate_departure_times(stop_times)

        stop_times = stop_times.drop("_interp_fraction")

        stop_times = _wrap_fixed_times(stop_times)

        # Recalculate travel times now that nulls are filled.
        stop_times = self.stop_times._add_shape_time_and_midnight_crossing(stop_times)

        return stop_times

    def _frequencies_to_stop_times(self, gtfs_lf):
        gtfs_lf = gtfs_lf.collect()
        frequencies_exist = (self.stop_times.frequencies is not None) and (
            gtfs_lf.select(
                (
                    (~pl.col("start_time").is_null()) & (~pl.col("start_time").is_nan())
                ).any()
            ).item()
        )
        gtfs_lf = gtfs_lf.lazy()

        if frequencies_exist:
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
                .with_columns(
                    pl.concat_str(
                        [
                            pl.col("trip_id"),
                            pl.lit("_"),
                            (
                                (
                                    pl.col("new_departure_time")
                                    - pl.col("start_time")
                                    - pl.col("shape_time_traveled")
                                )
                                / pl.col("headway_secs")
                            )
                            .ceil()
                            .cast(int),
                        ]
                    ).alias("trip_id")
                )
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
                pl.lit(1).alias("n_trips"),
            )

        return gtfs_lf
