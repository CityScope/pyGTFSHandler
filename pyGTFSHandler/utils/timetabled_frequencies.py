# -*- coding: utf-8 -*-
"""Feeds that publish a full timetable AND a `frequencies.txt` describing it.

In GTFS a trip listed in `frequencies.txt` is a template: it is repeated every `headway_secs` and its times in `stop_times.txt` are only
offsets. Some publishers instead write every vehicle as a trip with its own departure time and add, for each of them, the time band it
belongs to and the mean headway of that band. Expanding those rows repeats the whole band once per vehicle. Such a feed is recognised by
bands (same route, direction, service, start and end) that hold several trips departing at different times inside the band; its
`stop_times.txt` is the timetable and the rows of `frequencies.txt` have to be ignored.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import polars as pl

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    import os

MIN_SHARE = 0.5     # of the rows of a feed; published feeds have either about 1 or about 0


def is_timetable(frequencies: pl.DataFrame, first_departures: pl.DataFrame, trips: pl.DataFrame) -> bool:
    """Whether the rows of one feed's `frequencies.txt` describe trips that `stop_times.txt` already lists one by one.

    Args:
        frequencies: ``trip_id``, ``start_time`` and ``end_time`` (s).
        first_departures: ``trip_id`` and ``first_dep`` (s), the departure at the first stop.
        trips: ``trip_id``, ``route_id`` and, if known, ``direction_id`` and ``service_id``.

    Returns:
        True if at least half of the rows share their band with trips that depart at other times inside it.
    """
    if frequencies.height == 0:
        return False
    key = [c for c in ("route_id", "direction_id", "service_id") if c in trips.columns] + ["start_time", "end_time"]
    x = (
        frequencies.select("trip_id", "start_time", "end_time")
        .join(trips.select("trip_id", *key[:-2]).unique("trip_id"), on="trip_id")
        .join(first_departures.select("trip_id", "first_dep").unique("trip_id"), on="trip_id")
        .with_columns(pl.col("first_dep").is_between(pl.col("start_time"), pl.col("end_time")).alias("inside"))
    )
    shared = x.filter("inside").group_by(key).agg(pl.col("first_dep").n_unique().alias("times"), pl.len().alias("rows")).filter(pl.col("times") > 1)
    return int(shared["rows"].sum() or 0) >= MIN_SHARE * frequencies.height


def _seconds(column: str) -> pl.Expr:
    p = pl.col(column).str.strip_chars().str.split(":")
    part = lambda i: p.list.get(i, null_on_oob=True).cast(pl.Int64, strict=False)  # noqa: E731
    return part(0) * 3600 + part(1) * 60 + part(2).fill_null(0)


def folder_is_timetable(gtfs_dir: str | os.PathLike) -> bool:
    """:func:`is_timetable` of an unzipped GTFS folder (False without `frequencies.txt`).

    Args:
        gtfs_dir: The folder.
    """
    def scan(name: str) -> Optional[pl.LazyFrame]:
        f = Path(gtfs_dir) / name
        if not f.is_file() or f.stat().st_size == 0:
            return None
        lf = pl.scan_csv(f, infer_schema_length=0, truncate_ragged_lines=True)
        return lf.rename({c: c.replace("\ufeff", "").strip() for c in lf.collect_schema().names()})

    fr, st, tr = scan("frequencies.txt"), scan("stop_times.txt"), scan("trips.txt")
    if fr is None or st is None or tr is None:
        return False
    f = fr.select("trip_id", _seconds("start_time").alias("start_time"), _seconds("end_time").alias("end_time")).collect()
    if f.height == 0:
        return False
    first = st.select("trip_id", _seconds("departure_time").alias("first_dep")).join(f.lazy().select("trip_id").unique(), on="trip_id", how="semi").group_by("trip_id").agg(pl.col("first_dep").min()).collect()
    keep = [c for c in ("trip_id", "route_id", "direction_id", "service_id") if c in tr.collect_schema().names()]
    return is_timetable(f, first, tr.select(keep).collect())
