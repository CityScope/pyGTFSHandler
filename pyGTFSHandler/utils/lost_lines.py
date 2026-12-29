"""Lines that a newer version of a feed no longer runs, and a feed made of them from the older version."""
from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl

SHARED = 0.5   # part of the stops a line keeps, under the same name, to be the same line
_BY_TRIP = ("trips.txt", "stop_times.txt", "frequencies.txt")


def _table(feed: Path, name: str) -> pl.DataFrame:
    path = Path(feed) / name
    if not path.is_file() or not path.stat().st_size:
        return pl.DataFrame()
    t = pl.read_csv(path, infer_schema_length=0, truncate_ragged_lines=True, encoding="utf8-lossy")
    return t.rename({c: c.replace("\ufeff", "").strip(' "') for c in t.columns}).with_columns(pl.all().str.strip_chars())


def line_places(feed: Path) -> pl.DataFrame:
    """The lines with trips of an unpacked feed and where they stop.

    Args:
        feed: Folder of the feed.

    Returns:
        ``name`` (short name, else long name, else id; lower case), ``route_id`` (list) and ``places`` (list of rounded coordinates, about 100 m).
    """
    routes, trips, times, stops = (_table(feed, n) for n in ("routes.txt", "trips.txt", "stop_times.txt", "stops.txt"))
    names = [pl.col(c).replace("", None) for c in ("route_short_name", "route_long_name", "route_id") if c in routes.columns]
    place = [pl.col(c).cast(pl.Float64, strict=False).round(3).cast(pl.Utf8) for c in ("stop_lat", "stop_lon")]
    calls = times.select("trip_id", "stop_id").join(trips.select("trip_id", "route_id"), on="trip_id").select("route_id", "stop_id").unique()
    return (
        calls.join(stops.select("stop_id", pl.concat_str(place, separator=" ").alias("place")).unique("stop_id"), on="stop_id")
        .join(routes.select("route_id", pl.coalesce(names).str.to_lowercase().alias("name")).unique("route_id"), on="route_id")
        .group_by("name").agg(pl.col("route_id").unique().sort(), pl.col("place").drop_nulls().unique().alias("places")).sort("name")
    )


def lost_lines(feed: Path, older: Path, shared: float = SHARED) -> list[str]:
    """The ``route_id`` in ``older`` of the lines that ``feed`` does not run.

    Args:
        feed: Folder of the feed in use.
        older: Folder of an older version.
        shared: A line of the same name with this part of the older line's stops is the same line.

    Returns:
        Sorted route ids of the older version.
    """
    now = dict(line_places(feed).select("name", "places").iter_rows())
    out: list[str] = []
    for name, routes, places in line_places(older).iter_rows():
        kept = len(set(places) & set(now.get(name, ()))) / max(len(places), 1)
        if name not in now or kept < shared:
            out += routes
    return sorted(out)


def older_version_problem(feed: Path, older: Path, shared: float = SHARED) -> str:
    """Why an older version cannot stand in for a feed: a history can hold the file of another operator, or a broken one.

    Args:
        feed: Folder of the feed in use.
        older: Folder of the older version.
        shared: Part of the places served by ``feed`` that the older version must serve too, and part of its trips that need two calls.

    Returns:
        The problem, empty if there is none.
    """
    calls = _table(older, "stop_times.txt").group_by("trip_id").len()["len"]
    if not len(calls) or (calls >= 2).mean() < shared:
        return "most of its trips call at one stop"
    now, then = (set(line_places(f)["places"].explode(empty_as_null=True).drop_nulls().to_list()) for f in (feed, older))
    part = len(now & then) / max(len(now), 1)
    return "" if part >= shared else f"it serves {part:.0%} of the places of the newest file"


def write_lines(feed: Path, routes: list[str], out: Path) -> Path:
    """Copy of an unpacked feed with only some routes (stops, calendars and shapes stay whole).

    Args:
        feed: Folder of the feed.
        routes: Route ids kept.
        out: New folder.

    Returns:
        ``out``.
    """
    feed, out = Path(feed), Path(out)
    out.mkdir(parents=True)
    trips = _table(feed, "trips.txt").filter(pl.col("route_id").is_in(routes))
    for path in sorted(feed.glob("*.txt")):
        if path.name == "routes.txt":
            _table(feed, path.name).filter(pl.col("route_id").is_in(routes)).write_csv(out / path.name)
        elif path.name in _BY_TRIP:
            t = _table(feed, path.name)
            if t.width:
                t.join(trips.select("trip_id"), on="trip_id", how="semi").write_csv(out / path.name)
        else:
            shutil.copyfile(path, out / path.name)
    return out
