"""Which agencies of different feeds publish one service, and which are companies that compete on the same stops.

The agency name cannot tell: a public authority and its operator have different names for one bus, and one railway runs different trains
between the same stations. On the stop patterns that two agencies share, they are one service when any of these holds:

- at least ``ROUTES`` of the trips have a whole route of ``WHOLE`` stations or more that the other agency also runs: companies compete between
  a few stations, not at every stop of a long line (needs no names and no times);
- the lines have the same number on at least ``LINES`` of the trips;
- at least ``TIMES`` of the trips run at the same times in both, or ``LONG_TIMES`` of those of ``LONG`` stations or more
  (between few stations two companies often leave together);
- the agency has the same name and the lines have the same name, or no name.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

import polars as pl

ROUTES = 0.5
WHOLE = 8
LINES = 0.5
TIMES = 0.5
LONG_TIMES = 0.1
LONG = 5
PAIR = ["file_id", "agency", "other_file", "other_agency"]
_LEGAL = {"s", "a", "l", "u", "sa", "sl", "slu", "sau", "sal", "sll", "inc", "llc", "ltd", "gmbh", "ag", "co", "corp"}


def agency_key(name: str | None) -> str:
    """Agency name without accents, punctuation and legal forms."""
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    return " ".join(w for w in re.findall(r"[a-z0-9]+", text) if w not in _LEGAL)


def line_numbers(name: str | None) -> set[str]:
    """What identifies a line in its name: its numbers of two digits or more, else its words with a digit."""
    words = re.findall(r"[a-z0-9]+", (name or "").lower())
    numbers = {n.lstrip("0") for w in words for n in re.findall(r"\d{2,}", w)} - {""}
    return numbers or {w for w in words if any(c.isdigit() for c in w)}


def _met_trips(trips: pl.DataFrame, same: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """Per pair of agencies, the share of trips at the same times: of all (``times``) and of the long ones (``long_times``)."""
    at = trips.select(other="trip_id", other_file="file_id", other_agency="agency")
    met = same.join(at, on="other").select("trip_id", "other_file", "other_agency").unique().with_columns(pl.lit(True).alias("met"))
    each = trips.join(pairs, on=["stop_pattern_id", "file_id", "agency"]).join(met, on=["trip_id", "other_file", "other_agency"], how="left")
    met_trip = pl.col("met").fill_null(False)
    return each.group_by(PAIR).agg(met_trip.mean().alias("times"), met_trip.filter(pl.col("n") >= LONG).mean().fill_null(0.0).alias("long_times"))


def covers(a: frozenset, b: frozenset, near: dict, same: float) -> bool:
    """Whether ``a`` has at least ``same`` of the stations of ``b``."""
    return sum(s in a or any(o in a for o in near.get(s, ())) for s in b) >= same * len(b) - 1e-9


def _whole_routes(trips: pl.DataFrame, calls: pl.DataFrame, near: pl.DataFrame, same: float) -> pl.DataFrame:
    """Per pair of agencies, the share of trips with a whole route that the other also runs (``routes``)."""
    stations = calls.select("trip_id", "station").unique().group_by("trip_id").agg(pl.col("station").sort())
    routes = trips.join(stations, on="trip_id").group_by("stop_pattern_id", "file_id", "agency", "station").agg(pl.len().alias("runs"))
    others = dict(near.group_by("station").agg("other").iter_rows())
    total: Counter = Counter()
    whole: Counter = Counter()
    for _, part in routes.group_by("stop_pattern_id"):
        by: dict[tuple, list] = defaultdict(list)
        for file, agency, names, runs in part.select("file_id", "agency", "station", "runs").iter_rows():
            by[(file, agency)].append((frozenset(names), runs))
        for a, b in ((a, b) for a in by for b in by if a[0] != b[0]):
            for route, runs in by[a]:
                total[(*a, *b)] += runs
                if len(route) >= WHOLE and any(covers(r, route, others, same) and covers(route, r, others, same) for r, _ in by[b]):
                    whole[(*a, *b)] += runs
    kinds = {"file_id": trips.schema["file_id"], "agency": pl.Utf8, "other_file": trips.schema["file_id"], "other_agency": pl.Utf8, "routes": pl.Float64}
    return pl.DataFrame([(*k, whole[k] / n) for k, n in total.items()], schema=kinds, orient="row")


def compare_agencies(trips: pl.DataFrame, same: pl.DataFrame, calls: pl.DataFrame, near: pl.DataFrame, part_of: float) -> pl.DataFrame:
    """The pairs of agencies of different feeds with a common stop pattern, and whether they publish one service.

    Args:
        trips: ``trip_id``, ``stop_pattern_id``, ``file_id``, ``agency``, ``line`` and ``n`` (stations), one row per trip.
        same: ``trip_id``, ``other``: trips of two feeds at the same stations and times (``feed_conflicts.same_times``).
        calls: ``trip_id``, ``station``.
        near: ``station``, ``other``: stations taken as the same one (both ways listed).
        part_of: Part of the stations of both routes that makes them one.

    Returns:
        ``file_id``, ``agency``, ``other_file``, ``other_agency`` (both ways), ``routes``, ``lines``, ``times``, ``long_times`` (shares of trips) and ``one``.
    """
    part = trips.group_by("stop_pattern_id", "file_id", "agency").agg(pl.len().alias("runs"), pl.col("line").unique())
    texts = pl.List(pl.Utf8)
    part = part.with_columns(
        pl.col("line").map_elements(lambda names: sorted(set().union(*map(line_numbers, names))), return_dtype=texts).alias("numbers"),
        pl.col("line").map_elements(lambda names: sorted({(n or "").strip().lower() for n in names}), return_dtype=texts).alias("names"))
    other = part.select("stop_pattern_id", other_file="file_id", other_agency="agency", other_numbers="numbers", other_names="names")
    pairs = part.join(other, on="stop_pattern_id").filter(pl.col("file_id") != pl.col("other_file"))

    def share(ok: pl.Expr) -> pl.Expr:
        return (ok * pl.col("runs")).sum() / pl.col("runs").sum()

    common = pl.col("names").list.set_intersection("other_names").list.len() > 0
    blank = (pl.col("names") == [""]) | (pl.col("other_names") == [""])
    out = pairs.group_by(PAIR).agg(share(pl.col("numbers").list.set_intersection("other_numbers").list.len() > 0).alias("lines"), share(common | blank).alias("_names"))
    out = out.join(_met_trips(trips, same, pairs.select("stop_pattern_id", *PAIR)), on=PAIR).join(_whole_routes(trips, calls, near, part_of), on=PAIR)
    key = [pl.col(c).map_elements(agency_key, return_dtype=pl.Utf8) for c in ("agency", "other_agency")]
    one = (pl.col("routes") >= ROUTES) | (pl.col("lines") >= LINES) | (pl.col("times") >= TIMES) | (pl.col("long_times") >= LONG_TIMES) | ((key[0] == key[1]) & (pl.col("_names") >= LINES))
    out = out.with_columns(one.alias("one")).drop("_names")
    back = out.select(file_id="other_file", agency="other_agency", other_file="file_id", other_agency="agency", _back="one")
    return out.join(back, on=PAIR, how="left").with_columns(pl.col("one") | pl.col("_back").fill_null(False)).drop("_back").sort(PAIR)


def service_groups(trips: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """The agencies of each pattern joined into services by the ``pairs``.

    Args:
        trips: ``stop_pattern_id``, ``file_id``, ``agency``.
        pairs: Result of :func:`compare_agencies`.

    Returns:
        ``stop_pattern_id``, ``file_id``, ``agency``, ``service`` (number within the pattern).
    """
    linked = set(pairs.filter("one").select(PAIR).iter_rows())
    rows = []
    for (pattern,), part in trips.select("stop_pattern_id", "file_id", "agency").unique().sort("stop_pattern_id", "file_id", "agency").group_by("stop_pattern_id", maintain_order=True):
        groups: list[list[tuple]] = []
        for node in part.select("file_id", "agency").iter_rows():
            near = [g for g in groups if any((*node, *m) in linked for m in g)]
            groups = [g for g in groups if g not in near] + [[node, *(m for g in near for m in g)]]
        rows += [(pattern, *node, i) for i, g in enumerate(groups) for node in g]
    return pl.DataFrame(rows, schema={"stop_pattern_id": pl.Utf8, "file_id": trips.schema["file_id"], "agency": pl.Utf8, "service": pl.Int64}, orient="row")
