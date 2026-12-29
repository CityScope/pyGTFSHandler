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
    """Ids of the trips visiting any of ``stop_ids``, reading only two columns.

    Args:
        gtfs_dir: Feed folders.
        stop_ids: Stops of interest, with their ``_file_<n>`` suffixes.
        check_files: As in the full read.
        min_file_id: As in the full read.
        collision_registry: As in the full read.

    Returns:
        Distinct ``trip_id``s.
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
    """Service and route ids used by ``trip_ids``, reading only three columns.

    Args:
        gtfs_dir: Feed folders.
        trip_ids: Trips of interest.
        check_files: As in the full read.
        min_file_id: As in the full read.
        collision_registry: As in the full read.

    Returns:
        ``(service_ids, route_ids)``.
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
