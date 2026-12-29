"""Whether two agencies run the same trips: do their timetables meet?

On every route of two stations or more that both run whole (90 % of the stations both ways), the departures of both at the first common station are paired one to one by
minute. Two vehicles cannot be there at once. Later stations are not used: authorities and operators estimate their times differently.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import polars as pl

PAIR = ["file_id", "agency", "other_file", "other_agency"]
_SPAN = 48 * 60
WHOLE = pl.List(pl.Struct({"pattern": pl.Utf8, "km": pl.Float64, "other_pace": pl.Boolean, "allowed": pl.Boolean}))
_PACE = 60   # s: smaller differences are the rounding of timetables


def covers(a: frozenset, b: frozenset, near: dict, same: float) -> bool:
    """Whether ``a`` has at least ``same`` of the stations of ``b``."""
    return sum(s in a or any(o in a for o in near.get(s, ())) for s in b) >= same * len(b) - 1e-9


def _met(a: list, b: list) -> int:
    """Departures (s) of ``a`` and ``b`` in the same minute, or all a minute before or after."""
    x, y = (np.bincount(np.asarray(v, float).astype(int) // 60 + 1, minlength=_SPAN)[:_SPAN] for v in (a, b))
    return int(max(np.minimum(x, np.roll(y, move)).sum() for move in (-1, 0, 1)))


def _other_pace(here: list[dict], there: list[dict], at: list[tuple]) -> bool:
    """Whether the usual times from the first common station to some other differ by more than ``_PACE``.

    Args:
        here: Trips of one agency on one sequence of stations.
        there: Trips of the other.
        at: Index of every common station in both sequences, in order.
    """
    usual = []
    for side, trips in enumerate((here, there)):
        took = np.array([[np.nan if t["times"][i[side]] is None else t["times"][i[side]] for i in at] for t in trips], float)
        with np.errstate(all="ignore"):
            usual.append(np.nanmedian(took - took[:, :1], axis=0) if len(at) > 1 else np.zeros(1))
    gap = np.abs(usual[0] - usual[1])
    return bool((gap[~np.isnan(gap)] > _PACE).any())


def departures_met(routes: pl.DataFrame, near: dict[str, list], same: float) -> pl.DataFrame:
    """Per pair of agencies of different feeds, how their timetables compare on the routes both run whole.

    Args:
        routes: ``stop_pattern_id``, ``direction_id``, ``file_id``, ``agency``, ``stations`` (list, in order), ``times`` (list, s), ``runs``,
            ``km`` (full length of the route) and ``allowed`` (its route may have competitors), one row per trip.
        near: ``{station: stations taken as the same one}``.
        same: Part of the stations of both routes that makes them one.

    Returns:
        ``file_id``, ``agency``, ``other_file``, ``other_agency`` (both ways), ``met`` (share of the shorter timetable), ``n_routes`` (whole routes in common) and ``whole`` (per pattern with one:
        length in km of the longer agency's route, whether all travel times differ, and whether both have a route that may have competitors).
    """
    met, most, common = defaultdict(int), defaultdict(int), defaultdict(int)
    whole: dict = defaultdict(dict)
    for (pattern, _), part in routes.group_by("stop_pattern_id", "direction_id"):
        if part["file_id"].n_unique() < 2:
            continue
        by: dict = defaultdict(lambda: defaultdict(list))
        for trip in part.iter_rows(named=True):
            trip["stations"] = tuple(trip["stations"])
            by[(trip["file_id"], trip["agency"])][trip["stations"]].append(trip)
        sets = {r: frozenset(r) for runs in by.values() for r in runs}
        for a, b in ((a, b) for a in by for b in by if a[0] != b[0]):
            key = (*a, *b)
            for route, runs in by[a].items():
                fits = [r for r in by[b] if covers(sets[r], sets[route], near, same) and covers(sets[route], sets[r], near, same)]
                starts, first = [], None
                for r in fits:
                    at = [(i, r.index(o)) for i, s in enumerate(route) for o in (s, *near.get(s, ())) if o in r]
                    if not at:
                        continue
                    first = at[0][0]
                    if len(at) > 1:
                        starts += [t["times"][at[0][1]] for t in by[b][r] if t["runs"] == 1]
                    old = whole[key].get(pattern, (0.0, True, False))
                    allowed = all(any(t["allowed"] for t in side) for side in (runs, by[b][r]))
                    whole[key][pattern] = (max(old[0], *(t["km"] or 0.0 for t in runs + by[b][r])), old[1] and _other_pace(runs, by[b][r], at), old[2] or allowed)
                if first is None:
                    continue
                common[key] += 1
                x, y = [t["times"][first] for t in runs if t["runs"] == 1], [s for s in starts if s is not None]
                x = [s for s in x if s is not None]
                if x and y:
                    met[key] += _met(x, y)
                    most[key] += min(len(x), len(y))
    rows = [(*k, met[k] / max(most[k], 1), n, [{"pattern": p, "km": km, "other_pace": c, "allowed": ok} for p, (km, c, ok) in whole[k].items()]) for k, n in common.items()]
    file = routes.schema["file_id"]
    schema = {"file_id": file, "agency": pl.Utf8, "other_file": file, "other_agency": pl.Utf8, "met": pl.Float64, "n_routes": pl.Int64, "whole": WHOLE}
    return pl.DataFrame(rows, schema=schema, orient="row")
