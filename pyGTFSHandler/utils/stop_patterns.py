"""Stop patterns: trips of one mode that call at the same stations in the same order, whatever their route or feed.

Two sequences share a pattern when at least ``SAME`` of the stations of the shorter one are found, in order, in the longer one, and
at least ``SAME`` of the stations of the longer one between the first and the last shared station are called at by both. ``b,c,d`` is part of
``a,b,c,d,e``; ``a,c,e`` is not. A sequence that fits several patterns (the trunk of two branches) gets, for each route, the pattern
the other trips of that route have; without one, the closest, then the one with most trips.

``direction_id`` is 0 for one direction of the pattern and 1 for the other.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

SAME = 0.9       # part of the stations two sequences share, in order, to have one pattern
OPPOSITE = 0.5   # the same for the two directions of one route: their streets and stops may differ
NEAR_M = 150.0   # stops of two feeds this close can be the same one in another place
_K = 10_000      # one shared station outweighs any number of skipped ones


def near_stations(stops: pl.DataFrame, distance: float = NEAR_M) -> pl.DataFrame:
    """Pairs of stations with stops of different feeds close to each other: each feed places the same stop on its own point.

    Args:
        stops: ``stop_id``, ``parent_station``, ``stop_lat``, ``stop_lon`` and ``file_id``.
        distance: Largest distance between the two stops (m).

    Returns:
        ``station`` and ``other``, both ways.
    """
    s = stops.select(pl.coalesce(pl.col("parent_station").cast(pl.Utf8).replace("", None), "stop_id").alias("station"), "stop_lat", "stop_lon", "file_id").drop_nulls().unique()
    none = pl.DataFrame(schema={"station": pl.Utf8, "other": pl.Utf8})
    if s["file_id"].n_unique() < 2:
        return none
    lat = np.radians(s["stop_lat"].to_numpy())
    lon = np.radians(s["stop_lon"].to_numpy())
    xyz = 6_371_000.0 * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    a, b = cKDTree(xyz).query_pairs(distance, output_type="ndarray").T
    other_feed = s["file_id"].to_numpy()[a] != s["file_id"].to_numpy()[b]
    a, b = s["station"].gather(a[other_feed]), s["station"].gather(b[other_feed])
    pairs = pl.concat([none, pl.DataFrame({"station": a, "other": b}), pl.DataFrame({"station": b, "other": a})])
    return pairs.filter(pl.col("station") != pl.col("other")).unique()


def shared_stations(short: np.ndarray, longs: list[np.ndarray], near: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Most stations of ``short`` found in order in each of ``longs``, and the stations of the long one skipped between them.

    Args:
        short: Station codes of one sequence.
        longs: Station codes of the sequences to compare with.
        near: Codes taken as the same station, by code.

    Returns:
        ``(shared, skipped)``, one value per long sequence; of the alignments with most shared stations, the one that skips fewest.
    """
    width = max(len(s) for s in longs)
    grid = np.full((len(longs), width), -1, dtype=np.int64)
    for i, s in enumerate(longs):
        grid[i, :len(s)] = s
    steps = np.arange(width)
    none = -_K * _K
    best = np.full((len(longs), width), none, dtype=np.int64)    # best score so far, less one per station skipped since
    top = np.zeros(len(longs), dtype=np.int64)
    for code in short:
        before = np.zeros_like(best)
        before[:, 1:] = np.maximum(best[:, :-1], 0)
        same = np.isin(grid, near[code]) if near and code in near else grid == code
        hit = np.where(same, _K + before, none)
        top = np.maximum(top, hit.max(axis=1))
        best = np.maximum.accumulate(np.maximum(hit, best) + steps, axis=1) - steps
    shared = -(-top // _K)
    return shared, shared * _K - top


def _score(short: np.ndarray, longs: list[np.ndarray], near: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Part of the short sequence that is shared, and part of the long one shared between its first and last shared station."""
    shared, skipped = shared_stations(short, longs, near)
    return shared / len(short), shared / np.maximum(shared + skipped, 1)


def _pairs(seq: np.ndarray) -> list[tuple[int, int]]:
    return list(zip(seq[:-1].tolist(), seq[1:].tolist()))


def _leaders(seqs: list[np.ndarray], trips: np.ndarray, same: float, near: dict | None = None) -> list[list[int]]:
    """For each sequence, the longest ones that contain it, best first (itself when none does)."""
    order = sorted(range(len(seqs)), key=lambda i: (-len(seqs[i]), -trips[i], tuple(seqs[i].tolist())))
    leaders = [[i] for i in range(len(seqs))]
    by_pair: dict = defaultdict(list)
    for i in order:
        found = sorted({j for p in _pairs(seqs[i]) for j in by_pair.get(p, ())})
        if found:
            a, b = _score(seqs[i], [seqs[j] for j in found], near)
            ok = np.flatnonzero((a >= same - 1e-9) & (b >= same - 1e-9))
            if ok.size:
                leaders[i] = [found[k] for k in sorted(ok, key=lambda k: (-(a[k] + b[k]), -trips[found[k]], found[k]))]
                continue
        for p in set(_pairs(seqs[i])):
            by_pair[p].append(i)
    return leaders


def _by_route(leaders: list[list[int]], routes: list[dict]) -> list[dict]:
    """Leader of each sequence for each of its routes: of several, the one most trips of the route have for certain."""
    sure: dict = defaultdict(int)
    for i, options in enumerate(leaders):
        if len(options) == 1:
            for r, ids in routes[i].items():
                sure[r, options[0]] += len(ids)
    return [{r: max(options, key=lambda j: sure.get((r, j), 0)) for r in routes[i]} for i, options in enumerate(leaders)]


def _opposites(leads: list[int], seqs: list[np.ndarray], trips: dict, routes: dict, same: float, opposite: float, near: dict | None = None) -> dict[int, int]:
    """The leader that runs the other way, for each leader that has one."""
    by_pair, by_route = defaultdict(set), defaultdict(set)
    for j in leads:
        for p in _pairs(seqs[j]):
            by_pair[p].add(j)
        for r in routes[j]:
            by_route[r].add(j)
    options = []
    for i in leads:
        back = seqs[i][::-1]
        others = {j for r in routes[i] for j in by_route[r]} | {j for p in _pairs(back) for j in by_pair.get(p, ())}
        others = sorted(j for j in others if j != i and (len(seqs[j]), j) > (len(seqs[i]), i))   # each pair once, the shorter one first
        if not others:
            continue
        a, b = _score(back, [seqs[j] for j in others], near)
        forward, _ = _score(seqs[i], [seqs[j] for j in others], near)
        for k, j in enumerate(others):
            full = a[k] >= same - 1e-9 and b[k] >= same - 1e-9
            if full or (a[k] >= opposite and a[k] > forward[k] and routes[i] & routes[j]):
                options.append((not full, -a[k], -(trips[i] + trips[j]), i, j))
    other: dict[int, int] = {}
    for *_, i, j in sorted(options):
        if i not in other and j not in other:
            other[i], other[j] = j, i
    return other


def _sequences(calls: pl.DataFrame) -> pl.DataFrame:
    """One row per mode and station sequence (consecutive repeats once): the trips that have it and their routes, in the same order."""
    return (
        calls.sort("trip_id", "stop_sequence")
        .filter((pl.col("station") != pl.col("station").shift(1).over("trip_id")).fill_null(True))
        .group_by("trip_id", maintain_order=True)
        .agg(pl.col("station"), pl.col("mode").first(), pl.col("route_id").first())
        .with_columns(pl.col("station").list.join("\x1f").alias("key"))
        .group_by("mode", "key", maintain_order=True)
        .agg(pl.col("station").first(), pl.col("trip_id"), pl.col("route_id"))
        .sort("mode", "key")
    )


def stop_patterns(calls: pl.DataFrame, same: float = SAME, opposite: float = OPPOSITE, near: pl.DataFrame | None = None) -> pl.DataFrame:
    """The stop pattern and the direction of each trip.

    Args:
        calls: ``trip_id``, ``stop_sequence``, ``station`` (parent station or stop group), ``mode`` and ``route_id``, one row per call.
        same: Part of the stations two sequences must share, in order, to have one pattern.
        opposite: The same for the two directions of one route.
        near: ``station``, ``other``: stations taken as the same one (both ways listed).

    Returns:
        ``trip_id``, ``stop_pattern_id`` (mode and hash of the longest sequence) and ``direction_id`` (0 or 1), one row per trip.
    """
    rows = []
    for (mode,), part in _sequences(calls).group_by("mode", maintain_order=True):
        codes = {s: i for i, s in enumerate(sorted(part["station"].explode(empty_as_null=True).unique().to_list()))}
        close = _near_codes(near, codes)
        names = part["station"].to_list()
        seqs = [np.array([codes[s] for s in seq], dtype=np.int64) for seq in names]
        n = part["trip_id"].list.len().to_numpy().astype(np.int64)
        by_route: list[dict] = []
        for ids, rs in zip(part["trip_id"].to_list(), part["route_id"].to_list()):
            by_route.append(defaultdict(list))
            for t, r in zip(ids, rs):
                by_route[-1][r].append(t)
        leader = _by_route(_leaders(seqs, n, same, close), by_route)
        trips: dict = defaultdict(int)
        routes: dict = defaultdict(set)
        for i, chosen in enumerate(leader):
            for r, j in chosen.items():
                trips[j] += len(by_route[i][r])
                routes[j].add(r)
        leads = sorted(trips)
        other = _opposites(leads, seqs, trips, routes, same, opposite, close)
        name = {}
        for j in leads:
            pair = sorted({j, other.get(j, j)}, key=lambda k: (-trips[k], names[k]))
            digest = hashlib.blake2b("\x1f".join(names[pair[0]]).encode(), digest_size=8).hexdigest()
            name[j] = (f"{mode}_{digest}", pair.index(j))
        rows += [(by_route[i][r], *name[j]) for i, chosen in enumerate(leader) for r, j in chosen.items()]
    schema = {"trip_id": pl.List(pl.Utf8), "stop_pattern_id": pl.Utf8, "direction_id": pl.Int32}
    return pl.DataFrame(rows, schema=schema, orient="row").explode("trip_id", empty_as_null=True)


def _near_codes(near: pl.DataFrame | None, codes: dict) -> dict:
    """Station code -> codes of the stations taken as the same one, itself included."""
    out: dict = {}
    if near is not None:
        for a, b in near.select("station", "other").iter_rows():
            if a in codes and b in codes:
                out.setdefault(codes[a], [codes[a]]).append(codes[b])
    return {a: np.array(b) for a, b in out.items()}
