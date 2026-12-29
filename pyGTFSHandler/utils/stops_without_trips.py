"""Which stops of a feed no trip calls at (a feed that publishes them has probably lost the services of some operator), and which lines call at every stop."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    from typing import Iterable
    import os


def _scan(feed, name):
    import polars as pl

    lf = pl.scan_csv(Path(feed) / name, infer_schema_length=0, truncate_ragged_lines=True)
    return lf.rename({c: c.replace("\ufeff", "").strip(' "') for c in lf.collect_schema().names()}).with_columns(pl.all().str.strip_chars())


def read_stops(feed: str | os.PathLike) -> pd.DataFrame:
    """``lat, lon, served`` of the stops of an unpacked feed (``served``: some trip calls at it, on any day). Stations and entrances are left out; a feed that cannot be read gives an empty table.

    Args:
        feed: Folder with ``stops.txt`` and ``stop_times.txt``.
    """
    import polars as pl

    read = lambda name: _scan(feed, name)   # noqa: E731

    try:
        used = set(read("stop_times.txt").select(pl.col("stop_id").str.strip_chars().unique()).collect()["stop_id"])
        s = read("stops.txt").collect().to_pandas()
    except Exception:  # noqa: BLE001 - a broken feed has no say
        return pd.DataFrame(columns=["lat", "lon", "served"])
    if "location_type" in s:
        s = s[s["location_type"].fillna("0").isin(["0", "", "0.0"])]
    t = pd.DataFrame({"lat": pd.to_numeric(s["stop_lat"], errors="coerce"), "lon": pd.to_numeric(s["stop_lon"], errors="coerce"), "served": s["stop_id"].str.strip().isin(used)})
    return t.dropna()


def read_lines(feed: str | os.PathLike, services: Iterable[str] | None = None) -> pd.DataFrame:
    """``lat, lon, line`` of an unpacked feed: every stop with each route (``<feed folder>|<route_id>``) that calls at it. A feed that cannot be read gives an empty table.

    Args:
        feed: Folder with ``stops.txt``, ``stop_times.txt`` and ``trips.txt``.
        services: The ``service_id`` that count (those of one day); None = all.
    """
    import polars as pl

    try:
        t = _scan(feed, "trips.txt").select("trip_id", "route_id", "service_id")
        if services is not None:
            t = t.filter(pl.col("service_id").is_in(list(services)))
        at = _scan(feed, "stop_times.txt").select("trip_id", "stop_id").join(t, on="trip_id").select("stop_id", "route_id").unique()
        s = _scan(feed, "stops.txt").select("stop_id", pl.col("stop_lat").cast(pl.Float64, strict=False).alias("lat"), pl.col("stop_lon").cast(pl.Float64, strict=False).alias("lon"))
        d = at.join(s, on="stop_id").drop_nulls().collect().to_pandas()
    except Exception:  # noqa: BLE001 - a broken feed has no say
        return pd.DataFrame(columns=["lat", "lon", "line"])
    return d.assign(line=Path(feed).name + "|" + d["route_id"])[["lat", "lon", "line"]]
