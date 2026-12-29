"""The same service published by several feeds: which feed keeps each stop pattern on a service day.

Per pattern, service (``one_service``) and feed, the timetable runs from its first to its last departure, widened by half a headway on each side
(headway = service hours / trips). Feeds whose times do not overlap complement each other (day and night service). Of the feeds that
do overlap, the set with most trips is kept.

A run listed by two feeds under different patterns is found by its times (:func:`same_times`).
"""
from __future__ import annotations

from itertools import combinations

import polars as pl

DAY = 86_400
TOLERANCE_S = 120   # times of one run in two feeds
MAX_FEEDS = 12   # more feeds than this on one pattern: sets are built one feed at a time, not all compared


def _segments(start: float, end: float) -> list[tuple[float, float]]:
    """A time interval as parts of one day; what passes midnight continues at 0 h."""
    if end - start >= DAY:
        return [(0.0, float(DAY))]
    a, b = start % DAY, end % DAY
    return [(a, b)] if a <= b else [(a, float(DAY)), (0.0, b)]


def _overlap(a: dict, b: dict) -> bool:
    return any(x0 < y1 and y0 < x1 for x0, x1 in a["times"] for y0, y1 in b["times"])


def _best_set(feeds: list[dict]) -> list[dict]:
    """The feeds without overlaps between them that run most trips."""
    feeds = sorted(feeds, key=lambda f: (-f["n_trips"], f["file_id"]))
    if len(feeds) > MAX_FEEDS:
        kept: list[dict] = []
        for f in feeds:
            if not any(_overlap(f, k) for k in kept):
                kept.append(f)
        return kept
    sets = (s for n in range(1, len(feeds) + 1) for s in combinations(feeds, n) if not any(_overlap(a, b) for a, b in combinations(s, 2)))
    return list(max(sets, key=lambda s: (sum(f["n_trips"] for f in s), -len(s))))


def pattern_service(trips: pl.DataFrame) -> pl.DataFrame:
    """Timetable of each service of a stop pattern in each feed.

    Args:
        trips: ``stop_pattern_id``, ``service`` (``one_service.service_groups``), ``direction_id``, ``file_id``, ``first`` and ``last`` (s, first departure of the first and last run)
            and ``runs`` (1, or the runs of a frequency), one row per trip or frequency window.

    Returns:
        ``stop_pattern_id``, ``service``, ``file_id``, ``start``, ``end`` (s), ``n_trips`` and ``headway_s`` (per direction).
    """
    return (
        trips.group_by("stop_pattern_id", "service", "file_id")
        .agg(pl.col("first").min().alias("start"), pl.col("last").max().alias("end"), pl.col("runs").sum().alias("n_trips"), pl.col("direction_id").n_unique().alias("_ways"))
        .with_columns((pl.col("end") - pl.col("start")).truediv(pl.col("n_trips") / pl.col("_ways")).alias("headway_s"))
        .drop("_ways")
        .sort("stop_pattern_id", "service", "file_id")
    )


def feed_conflicts(trips: pl.DataFrame) -> pl.DataFrame:
    """The services that several feeds publish on one pattern and the feeds that keep them.

    Args:
        trips: See :func:`pattern_service`.

    Returns:
        The table of :func:`pattern_service` for the services present in more than one feed, with ``kept``.
    """
    key = ["stop_pattern_id", "service"]
    service = pattern_service(trips).filter(pl.len().over(key) > 1)
    keep = []
    for _, part in service.group_by(key, maintain_order=True):
        feeds = [r | {"times": _segments(r["start"] - r["headway_s"] / 2, r["end"] + r["headway_s"] / 2)} for r in part.iter_rows(named=True)]
        keep += [(f["stop_pattern_id"], f["service"], f["file_id"], True) for f in _best_set(feeds)]
    kept = pl.DataFrame(keep, schema={"stop_pattern_id": pl.Utf8, "service": pl.Int64, "file_id": service.schema["file_id"], "kept": pl.Boolean}, orient="row")
    return service.join(kept, on=[*key, "file_id"], how="left").with_columns(pl.col("kept").fill_null(False)).sort(*key, "file_id")


def same_times(calls: pl.DataFrame, near: pl.DataFrame, same: float, tolerance_s: float = TOLERANCE_S) -> pl.DataFrame:
    """Pairs of trips of two feeds where one is at ``same`` of the stations of the other at the same times.

    Args:
        calls: ``trip_id``, ``file_id``, ``mode``, ``station`` and ``time`` (s), without trips of frequencies.
        near: ``station``, ``other``: stations taken as the same one (both ways listed).
        same: Part of the stations of the shorter trip.
        tolerance_s: Largest difference of time (s).

    Returns:
        ``trip_id`` (the one with fewer stations; if equal, of the feed with fewer trips), ``other`` and ``rank`` (order of ``trip_id``, shortest first).
    """
    calls = calls.drop_nulls(["station", "time"]).unique(["trip_id", "station"], keep="first", maintain_order=True)
    trips = calls.group_by("trip_id").agg(pl.len().alias("n"), pl.col("file_id").first()).filter(pl.col("n") >= 2)
    trips = trips.with_columns(pl.len().over("file_id").alias("size")).sort("n", "size", "file_id", "trip_id").with_row_index("rank")
    here = calls.join(trips.select("trip_id", "rank", "n"), on="trip_id").select("rank", "n", "file_id", "mode", "station", "time", (pl.col("time") // tolerance_s).cast(pl.Int64).alias("slot"))
    there = pl.concat([here, here.join(near, on="station").with_columns(pl.col("other").alias("station")).drop("other")])
    there = there.with_columns(pl.concat_list(pl.col("slot") - 1, "slot", pl.col("slot") + 1).alias("slot")).explode("slot", empty_as_null=True)
    there = there.select("mode", "station", "slot", pl.col("rank").alias("by"), pl.col("file_id").alias("_f"), pl.col("time").alias("_t"))
    met = here.lazy().join(there.lazy(), on=["mode", "station", "slot"]).filter((pl.col("file_id") != pl.col("_f")) & (pl.col("by") > pl.col("rank")) & ((pl.col("time") - pl.col("_t")).abs() <= tolerance_s))
    met = met.group_by("rank", "by").agg(pl.col("station").n_unique().alias("met"), pl.col("n").first()).filter(pl.col("met") >= same * pl.col("n") - 1e-9)
    names = trips.select(pl.col("rank"), "trip_id")
    met = met.select("rank", "by").collect().join(names, on="rank").join(names.rename({"rank": "by", "trip_id": "other"}), on="by")
    return met.select("trip_id", "other", "rank").sort("rank", "other")


def repeated_trips(pairs: pl.DataFrame) -> list[str]:
    """The trips to remove among the ``pairs`` of :func:`same_times`: the shorter of each two, unless the other one is removed too."""
    gone: set[str] = set()
    for trip, others in pairs.sort("rank", descending=True).group_by("trip_id", maintain_order=True).agg("other").iter_rows():
        if any(o not in gone for o in others):
            gone.add(trip)
    return sorted(gone)
