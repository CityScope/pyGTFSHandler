"""Trip, service and route ids touching given stops."""
from typing import Dict, List, Optional
import polars as pl
from .. import gtfs_checker

from .csv_reading import (
    read_csv_list,
)
from .gtfs_files import (
    search_file,
)




def trip_ids_touching_stops(
    gtfs_dir: List,
    stop_ids: List[str],
    check_files: bool = True,
    min_file_id: int = 0,
    collision_registry: Optional[Dict[str, pl.DataFrame]] = None,
) -> List[str]:
    """Cheap first pass over `stop_times.txt` to find which `trip_id`s visit any of `stop_ids`.

    Purpose: when an AOI has already narrowed `stops.txt` down to a small
    in-scope stop set (see `Stops.load`'s `aoi` handling), the *rest* of a
    feed's loading pipeline (`Trips.load` -> `StopTimes.load`) has
    historically had no cheap way to know which trips are actually
    relevant before reading, normalizing, and sequence-correcting the
    **entire** `stop_times.txt` across every loaded directory -- on a
    multi-feed, wide-area GTFS set (e.g. a state-wide search that also
    picks up nationwide operators like Amtrak/Flixbus, whose stop_times
    are >99% outside any one city's AOI) that means fully materializing
    and processing millions of irrelevant rows before ever discarding
    them, which is expensive and, on a large enough combined feed, can
    exhaust available memory.

    This function only reads `trip_id` + `stop_id` (a narrow lazy
    projection pushed down into `scan_csv`, not the full row), filters to
    `stop_ids`, and returns the distinct `trip_id`s -- meant to be passed
    into `Trips.load(trip_ids=...)` so that both `Trips` and (via
    `trips.trip_ids`) the subsequent `StopTimes.load` only ever read the
    trips that actually touch the AOI, while still loading each such
    trip's **complete** stop sequence (not row-filtered) so downstream
    sequence-correction/time-interpolation keeps its full context.

    Args:
        gtfs_dir: List of GTFS directory paths (already resolved).
        stop_ids: In-scope stop ids (already AOI-filtered, e.g.
            `stops.stop_ids`), used verbatim as the filter set -- these are
            expected to already carry any `_file_<n>` suffix consistent
            with `collision_registry`, same as every other id passed
            between these loaders.
        check_files: Forwarded to `read_csv_list`, exactly as `_read_stop_times` uses it, so id
            suffixing is decided identically here and in the real read.
        min_file_id: Forwarded to `read_csv_list`, exactly as `_read_stop_times` uses it, so id
            suffixing is decided identically here and in the real read.
        collision_registry: Forwarded to `read_csv_list`, exactly as `_read_stop_times` uses it, so id
            suffixing is decided identically here and in the real read.

    Returns:
        List of distinct `trip_id` values (plain Python list, since
        callers pass this straight into `filter_by_id_column`); empty list
        if `stop_times.txt` has no rows for any of `stop_ids` (or
        `stop_ids` itself is empty).
    """
    if not stop_ids:
        return []

    paths = [search_file(str(d), "stop_times.txt") for d in gtfs_dir]
    schema_dict, _ = gtfs_checker.get_df_schema_dict("stop_times.txt")
    lf = read_csv_list(
        paths, schema_overrides=schema_dict, check_files=check_files,
        min_file_id=min_file_id, collision_registry=collision_registry,
    )
    if lf is None:
        return []

    cols = lf.collect_schema().names()
    if "trip_id" not in cols or "stop_id" not in cols:
        return []

    trip_ids = (
        lf.select("trip_id", "stop_id")
        .filter(pl.col("stop_id").is_in(stop_ids))
        .select(pl.col("trip_id").unique())
        .collect()["trip_id"]
        .to_list()
    )
    return trip_ids


def service_and_route_ids_for_trips(
    gtfs_dir: List,
    trip_ids: List[str],
    check_files: bool = True,
    min_file_id: int = 0,
    collision_registry: Optional[Dict[str, pl.DataFrame]] = None,
) -> tuple[List[str], List[str]]:
    """Cheap first pass over `trips.txt` to find which `service_id`s/`route_id`s an AOI-restricted trip set uses.

    Purpose: mirrors `trip_ids_touching_stops` one hop further down the
    cascade. Once an AOI has narrowed `stops.txt` -> `stop_times.txt` down
    to `trip_ids_touching_stops(...)`'s trip set, `Calendar.load` and
    `Routes.load` still had no way to know which `service_id`s/`route_id`s
    are actually relevant -- both were read (and, for `Calendar`, joined
    against every calendar/calendar_dates row) in full before `Trips.load`
    ever ran, on a multi-feed wide-area GTFS set that means fully reading
    every operator's calendar and every operator's routes.txt (including
    e.g. a nationwide Amtrak/Flixbus feed's routes) even though only a
    handful of them ever serve the AOI.

    This function only reads `trip_id` + `service_id` + `route_id` (a
    narrow lazy projection pushed down into `scan_csv`, not the full row),
    filters to `trip_ids`, and returns the distinct `service_id`s and
    `route_id`s -- meant to be intersected into the `service_ids`/
    `route_ids` filters passed to `Calendar.load`/`Routes.load` so both
    only ever read the calendar/route rows the AOI-restricted trip set
    actually references.

    Args:
        gtfs_dir: List of GTFS directory paths (already resolved).
        trip_ids: In-scope trip ids (already AOI-filtered, e.g. the output
            of `trip_ids_touching_stops`), used verbatim as the filter set.
        check_files: Forwarded to `read_csv_list`, exactly as `_read_trips` uses it, so id
            suffixing is decided identically here and in the real read.
        min_file_id: Forwarded to `read_csv_list`, exactly as `_read_trips` uses it, so id
            suffixing is decided identically here and in the real read.
        collision_registry: Forwarded to `read_csv_list`, exactly as `_read_trips` uses it, so id
            suffixing is decided identically here and in the real read.

    Returns:
        `(service_ids, route_ids)` -- plain Python lists of distinct
        values; both empty if `trips.txt` has no rows for any of
        `trip_ids` (or `trip_ids` itself is empty).
    """
    if not trip_ids:
        return [], []

    paths = [search_file(str(d), "trips.txt") for d in gtfs_dir]
    schema_dict, _ = gtfs_checker.get_df_schema_dict("trips.txt")
    lf = read_csv_list(
        paths, schema_overrides=schema_dict, check_files=check_files,
        min_file_id=min_file_id, collision_registry=collision_registry,
    )
    if lf is None:
        return [], []

    cols = lf.collect_schema().names()
    if "trip_id" not in cols:
        return [], []

    select_cols = ["trip_id"]
    if "service_id" in cols:
        select_cols.append("service_id")
    if "route_id" in cols:
        select_cols.append("route_id")

    filtered = lf.select(select_cols).filter(pl.col("trip_id").is_in(trip_ids)).collect()

    service_ids = (
        filtered["service_id"].unique().drop_nulls().to_list() if "service_id" in select_cols else []
    )
    route_ids = (
        filtered["route_id"].unique().drop_nulls().to_list() if "route_id" in select_cols else []
    )
    return service_ids, route_ids
