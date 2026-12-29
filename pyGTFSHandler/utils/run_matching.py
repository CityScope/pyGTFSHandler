"""One service in two timetables: which runs to remove so that no stop is left with less service than the better feed gives it.

The runs of the feed that loses a pattern are paired one to one, by time, with those of the feeds that keep it. Of each pair the run
with fewer stations goes: the short one if a long one contains it. A run without a pair stays, because it is more service.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from .departures import covers


def _gaps(xs: Sequence[dict], ys: Sequence[dict], near: dict) -> np.ndarray:
    """Time differences (s) between two groups of runs at the first station they share."""
    for s in xs[0]:
        o = next((o for o in (s, *near.get(s, ())) if o in ys[0]), None)
        if o is not None:
            return np.abs(np.array([x[s] for x in xs])[:, None] - np.array([y[o] for y in ys])[None])
    return np.full((len(xs), len(ys)), np.inf)


def _pair(xs: list, ys: list, runs: dict, near: dict, within: float) -> list[tuple]:
    """Pairs ``(x, y)`` nearest in time, each run once."""
    x, y = [runs[i] for i in xs], [runs[i] for i in ys]
    gap = _gaps(x, y, near)
    used_x, used_y, out = set(), set(), []
    for k in np.argsort(gap, axis=None, kind="stable"):
        i, j = divmod(int(k), len(ys))
        if i not in used_x and j not in used_y and gap[i, j] <= within and np.isfinite(gap[i, j]):
            used_x.add(i)
            used_y.add(j)
            out.append((xs[i], ys[j]))
            if len(out) == min(len(xs), len(ys)):
                break
    return out


def removed_runs(lost: Sequence[str], kept: Sequence[str], runs: dict[str, dict], near: dict[str, list], same: float, within: float = np.inf) -> list[str]:
    """The runs to remove in one direction of a pattern.

    Args:
        lost: Trips of the feeds that lose the pattern.
        kept: Trips of the feeds that keep it.
        runs: ``{trip: {station: time (s)}}``, stations in order.
        near: ``{station: stations taken as the same one}``.
        same: Part of the stations of a run that its pair must have.
        within: Largest time between the two runs of a pair (s).

    Returns:
        The trip ids.
    """
    sets: dict = {t: frozenset(runs[t]) for t in (*lost, *kept)}
    left, free = defaultdict(list), defaultdict(list)
    for t in lost:
        left[sets[t]].append(t)
    for t in kept:
        free[sets[t]].append(t)
    gone: list[str] = []
    for kept_is_longer in (True, False):
        for a in sorted(left, key=lambda s: (-len(s), sorted(s))):
            fits = [b for b in free if (covers(b, a, near, same) if kept_is_longer else covers(a, b, near, same))]
            for b in sorted(fits, key=lambda s: (abs(len(s) - len(a)), sorted(s))):
                if not left[a] or not free[b]:
                    continue
                for x, y in _pair(left[a], free[b], runs, near, within):
                    left[a].remove(x)
                    free[b].remove(y)
                    gone.append(x if kept_is_longer else y)
    return gone
