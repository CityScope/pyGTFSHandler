"""Route levels of a GTFS feed folder from where the stops of each route lie: ``local`` (at least ``small_share`` of the route's stops in one small unit, e.g. a county),
``interregional`` (stops in at least ``min_large`` large units, e.g. three states), else ``regional``. Whole feeds are read (no area crop), so a route that leaves an area keeps
all its stops. The stops get the sorted unique levels of the routes that serve them."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl

LOCAL_SHARE = 0.75
MIN_LARGE = 3


def locate(lat: np.ndarray|list, lon: np.ndarray|list, layer: gpd.GeoDataFrame, column: str) -> np.ndarray:
    """Value of ``column`` of the ``layer`` polygon containing each point (lon/lat); ``""`` outside every polygon."""
    pts = gpd.GeoDataFrame({"i": np.arange(len(lat))}, geometry=gpd.points_from_xy(lon, lat), crs=4326)
    j = gpd.sjoin(pts, layer.to_crs(4326)[[column, "geometry"]], how="left", predicate="within").drop_duplicates("i").set_index("i")
    return j[column].reindex(np.arange(len(lat))).fillna("").astype(str).to_numpy()


def _scan(folder: Path, name: str, columns: list) -> pl.DataFrame:
    f = Path(folder) / name
    head = pl.read_csv(f, n_rows=0, infer_schema=False).columns
    keep = {h: h.strip() for h in head if h.strip() in columns}
    return pl.scan_csv(f, infer_schema=False, truncate_ragged_lines=True).select(list(keep)).rename(keep).with_columns(pl.all().str.strip_chars())


def route_levels(folder: Path, small: gpd.GeoDataFrame, small_col: str, large: gpd.GeoDataFrame, large_col: str,
                 small_share: float = LOCAL_SHARE, min_large: int = MIN_LARGE) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(routes, stops)`` of a feed folder.

    ``routes``: ``route_id``, ``route_level``, ``n_stops``, ``main_small``, ``main_share``, ``n_large``, ``larges``.
    ``stops``: ``stop_id``, ``lat``, ``lon``, ``route_levels`` (unique levels of the routes serving the stop, ``; `` joined).
    """
    folder = Path(folder)
    stops = _scan(folder, "stops.txt", ["stop_id", "stop_lat", "stop_lon"]).collect().to_pandas()
    stops["lat"], stops["lon"] = pd.to_numeric(stops.pop("stop_lat"), errors="coerce"), pd.to_numeric(stops.pop("stop_lon"), errors="coerce")
    stops = stops.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    trips = _scan(folder, "trips.txt", ["trip_id", "route_id"])
    pairs = (_scan(folder, "stop_times.txt", ["trip_id", "stop_id"]).unique().join(trips, on="trip_id").select("route_id", "stop_id").unique().collect().to_pandas())
    pairs = pairs.merge(stops[["stop_id", "lat", "lon"]], on="stop_id", how="inner")
    st = stops.assign(s=locate(stops.lat.to_numpy(), stops.lon.to_numpy(), small, small_col), l=locate(stops.lat.to_numpy(), stops.lon.to_numpy(), large, large_col))
    pairs = pairs.merge(st[["stop_id", "s", "l"]], on="stop_id", how="left")
    rows = []
    for rid, g in pairs.groupby("route_id", sort=False):
        s = g.s[g.s != ""].value_counts()
        larges = sorted(set(g.l[g.l != ""]))
        n = len(g)
        share = float(s.iloc[0]) / n if len(s) else 0.0
        level = "interregional" if len(larges) >= min_large else "local" if share >= small_share else "regional"
        rows.append({"route_id": rid, "route_level": level, "n_stops": n, "main_small": s.index[0] if len(s) else "", "main_share": round(share, 3),
                     "n_large": len(larges), "larges": "; ".join(larges)})
    routes = pd.DataFrame(rows, columns=["route_id", "route_level", "n_stops", "main_small", "main_share", "n_large", "larges"])
    lv = pairs.merge(routes[["route_id", "route_level"]], on="route_id").groupby("stop_id")["route_level"].agg(lambda x: "; ".join(sorted(set(x)))).rename("route_levels")
    stops = stops[["stop_id", "lat", "lon"]].merge(lv, on="stop_id", how="inner")
    return routes, stops
