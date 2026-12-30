"""Opening dates of the stops of a feed: stops matched to dated stations by mode, place and name."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import shapely
from pygeofeatures.transport import existed, opening_dates
from pygeofeatures.transport.dates import earliest
from pygeofeatures.transport.names import clean_name
from pygeofeatures.transport.opening import MAX_DISTANCE_M
from pygeofeatures.transport.stations import MODES, load_osm_stations, load_wikidata_stations
from rapidfuzz import fuzz

from .gtfs_checker import extended_to_standard_route_type

#: smallest name similarity (0-100) of a ``name`` match
NAME_SCORE = 85.0
#: a ``name`` match is searched within this multiple of `MAX_DISTANCE_M`
NAME_REACH = 2.0
#: a ``near`` match (names differ or missing) is searched within this fraction of `MAX_DISTANCE_M`
NEAR_REACH = 0.5
_ROUTE_TYPE_MODES = {0: "tram", 1: "metro", 2: "rail", 3: "bus"}
_RESULT = {"opened": pl.String, "closed": pl.String, "bound": pl.String, "match": pl.String, "source": pl.String, "source_id": pl.String,
           "station_name": pl.String, "name_score": pl.Float64, "distance_m": pl.Float64}


def stop_mode(value: Any) -> Optional[str]:
    """Mode group of a mode name or a GTFS route type.

    Args:
        value: ``rail``, ``metro``, ``tram``, ``bus``, or a basic or extended route type.

    Returns:
        ``rail``, ``metro``, ``tram`` or ``bus``; None for anything else (ferry, cable).
    """
    if value in MODES:
        return value
    try:
        return _ROUTE_TYPE_MODES.get(extended_to_standard_route_type(int(value)))
    except (TypeError, ValueError):
        return None


def stop_dates(stops: pl.DataFrame, area: Any = None, stations: Optional[list] = None, roads: Optional[gpd.GeoDataFrame] = None,
               pbf: Union[str, Path, None] = None, cache_dir: Optional[Union[str, Path]] = None, client: Any = None) -> pl.DataFrame:
    """Opening date of each stop, per mode.

    Stops of one ``parent_station`` and mode share a result. Stations are of the same mode, not closed; in each source a station with a similar name
    comes before the nearest one, and the earliest date of the sources wins, never one as late as a known rebuild.

    Args:
        stops: ``stop_id``, ``stop_name``, ``stop_lat``, ``stop_lon``, ``mode`` (see `stop_mode`) and optionally ``parent_station``; one row per stop and mode.
        area: Area of the station sources; None = the box of the stops.
        stations: Station tables of `pygeofeatures.transport.stations` in order of preference; None loads Wikidata, then OpenStreetMap.
        roads: Road table: an undated bus stop gets the date of its road, as ``lower`` bound. None = no road dates.
        pbf: ``.osm.pbf`` of the OpenStreetMap stations; None chooses the source.
        cache_dir: Cache of the Wikidata answers.
        client: See `load_wikidata_stations`.

    Returns:
        ``stop_id``, ``mode`` (mode group), ``opened``, ``closed`` (partial ISO text), ``bound``, ``match`` (``name``, ``near``, ``road``), ``source``,
        ``source_id``, ``station_name``, ``name_score`` and ``distance_m``, in the order of ``stops``; null where no date is known.
    """
    rows = stops.with_columns(
        pl.Series("_mode", [stop_mode(v) for v in stops["mode"].to_list()], dtype=pl.String),
        pl.col("stop_id").cast(pl.String),
    )
    parent = pl.col("parent_station").cast(pl.String).replace("", None) if "parent_station" in stops.columns else pl.lit(None, pl.String)
    rows = rows.with_columns(pl.coalesce(parent, pl.col("stop_id")).alias("_place"))
    places = rows.filter(pl.col("_mode").is_not_null()).drop_nulls(["stop_lat", "stop_lon"]).group_by("_place", "_mode", maintain_order=True).agg(
        pl.col("stop_name").drop_nulls().first(), pl.col("stop_lat").mean(), pl.col("stop_lon").mean())
    found: list[dict] = [{c: None for c in _RESULT} for _ in range(places.height)]
    if places.height:
        points = gpd.GeoDataFrame({"mode": places["_mode"].to_list(), "name": places["stop_name"].to_list()},
                                  geometry=gpd.points_from_xy(places["stop_lon"].to_numpy(), places["stop_lat"].to_numpy()), crs=4326)
        area = tuple(points.total_bounds) if area is None else area
        if stations is None:
            wanted = [m for m in MODES if m in set(points["mode"])]
            stations = [load_wikidata_stations(area, wanted, client, cache_dir), load_osm_stations(area, wanted, pbf)]
        crs = points.estimate_utm_crs()
        seen: list[list] = [[] for _ in found]
        for table in stations:
            _match(found, points.to_crs(crs), table[table["end_date"].isna() & ~table["disused"]].to_crs(crs), seen)
        if roads is not None:
            _road_dates(found, points, area, roads)
    result = places.select("_place", "_mode").with_columns([pl.Series(c, [f[c] for f in found], dtype=t) for c, t in _RESULT.items()])
    return rows.select("stop_id", "_place", "_mode").join(result, on=["_place", "_mode"], how="left", maintain_order="left").drop("_place").rename({"_mode": "mode"})


def existed_at(stops: pl.DataFrame, date: Union[str, dt.date]) -> pl.Series:
    """Whether each stop existed on a day.

    Args:
        stops: Result of `stop_dates`.
        date: The day, as a date or ``YYYY-MM-DD``.

    Returns:
        Boolean series ``existed`` in the order of ``stops``; null = unknown.
    """
    table = pd.DataFrame({"start_date": stops["opened"].to_list(), "end_date": stops["closed"].to_list(), "bound": stops["bound"].to_list()}, dtype=object)
    return pl.Series("existed", [None if pd.isna(v) else bool(v) for v in existed(table, date)], dtype=pl.Boolean)


def _match(found: list, points: gpd.GeoDataFrame, table: gpd.GeoDataFrame, seen: list) -> None:
    """Adds to ``seen`` the station of each place in one table (both in one metric CRS), then sets the original opening in ``found``."""
    if not len(table):
        return
    geometry = np.asarray(table.geometry.values)
    at = np.asarray(points.geometry.values)
    modes = points["mode"].to_numpy()
    reach = np.array([MAX_DISTANCE_M[m] * NAME_REACH for m in modes])
    point, station = shapely.STRtree(geometry).query(at, predicate="dwithin", distance=reach)
    distance = shapely.distance(at[point], geometry[station])
    names, theirs = points["name"].to_numpy(dtype=object), table["name"].to_numpy(dtype=object)
    station_mode, start = table["mode"].to_numpy(dtype=object), table["start_date"].to_numpy(dtype=object)
    rebuilt = table["rebuilt"].to_numpy(dtype=object) if "rebuilt" in table.columns else np.full(len(table), None)
    candidates: dict[int, list] = {}
    for p, s, d in zip(point, station, distance):
        if station_mode[s] != modes[p]:
            continue
        mine, other = clean_name(names[p]), clean_name(theirs[s])
        score = fuzz.token_set_ratio(mine, other) if mine and other else None
        candidates.setdefault(int(p), []).append((float(d), int(s), score, None if score is None else fuzz.token_sort_ratio(mine, other)))
    for i, near in candidates.items():
        named = [c for c in near if c[2] is not None and c[2] >= NAME_SCORE]
        if named:
            # an undated namesake never hides a dated one of the same similarity
            best, kind = min(named, key=lambda c: (-c[2], -c[3], pd.isna(start[c[1]]) and pd.isna(rebuilt[c[1]]), c[0])), "name"
        else:
            best, kind = min(near), "near"
            if best[0] > MAX_DISTANCE_M[modes[i]] * NEAR_REACH:
                continue
        distance_m, s, score, _ = best
        row = table.iloc[s]
        seen[i].append({"opened": row["start_date"], "rebuilt": rebuilt[s], "bound": row["bound"], "match": kind, "source": row["source"],
                        "source_id": row["source_id"], "station_name": None if pd.isna(row["name"]) else row["name"], "name_score": score,
                        "distance_m": round(distance_m, 1)})
        first = earliest([c["opened"] for c in seen[i]], [c["rebuilt"] for c in seen[i]])
        found[i] = {k: None if first is None else seen[i][first].get(k) for k in _RESULT}


def _road_dates(found: list, points: gpd.GeoDataFrame, area: Any, roads: gpd.GeoDataFrame) -> None:
    """Road dates of the bus places still without a date."""
    todo = [i for i, f in enumerate(found) if f["opened"] is None and points["mode"].iat[i] == "bus"]
    if not todo:
        return
    dated = opening_dates(points.iloc[todo], area, mode="mode", stations=[], roads=roads)
    for i, (_, row) in zip(todo, dated.iterrows()):
        if not pd.isna(row["start_date"]):
            found[i].update(opened=row["start_date"], bound=row["bound"], match="road", source=row["source"], source_id=row["source_id"],
                            distance_m=round(float(row["distance_m"]), 1))
