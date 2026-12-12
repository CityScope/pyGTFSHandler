"""Bearings at a stop and the widest-gap split."""
import math
from typing import Dict, List, Optional






def _reconcile_fwd_bwd(fwd: Optional[float], bwd: Optional[float], method: str = "both") -> List[float]:
    """Forces a shape's forward/backward bearings through a stop to be exactly 180 degrees apart.

    `method` controls how the necessary rotation is distributed between
    the two raw readings:

    - `"both"` (default): rotates *both* readings toward each other by
      half the discrepancy, in opposite directions -- e.g. forward=30,
      backward=100 are 70 degrees short of the ideal 180 degrees apart,
      so forward moves -35 and backward moves +35, landing at 355/175.
      Neither raw reading is trusted over the other; each is corrected by
      the same amount.
    - `"forward"`: forward is left exactly as read; backward is fully
      replaced by `forward + 180`. Use when the forward bearing is the
      more trustworthy reading at this stop (e.g. it's a normal
      mid-shape point, while the backward reading comes from a noisier
      or more sparsely-spaced segment).
    - `"backward"`: backward is left exactly as read; forward is fully
      replaced by `backward + 180`. The mirror image of `"forward"`.

    At a shape's very first/last stop, only one of `fwd`/`bwd` exists (no
    previous/next point on that side). Rather than returning that single
    reading alone -- which would deny that stop the antipodal pair every
    other stop gets, reintroducing the near-duplicate-points-always-split
    problem right at what's often the anchor stop, since termini tend to
    have the most corroborating shapes -- the missing side is filled in as
    the existing reading plus 180. (`method` has no effect in this case --
    there's only one raw reading to keep either way.)

    Args:
        fwd: The raw forward bearing in degrees from north, or `None`/`NaN`
            if this stop is the shape's last point (no next point to
            compute a forward bearing from).
        bwd: The raw backward bearing in degrees from north, or
            `None`/`NaN` if this stop is the shape's first point.
        method: `"both"`, `"forward"`, or `"backward"` -- see above.

    Returns:
        A 2-element `[forward, backward]` pair, always exactly 180 degrees
        apart. An empty list if neither `fwd` nor `bwd` was available at
        all (e.g. a shape with only one stop total, so there's no
        previous/next point to compute a bearing from either way).
    """
    if method not in ("both", "forward", "backward"):
        raise ValueError(f"method must be 'both', 'forward', or 'backward', got {method!r}")

    fwd_ok = fwd is not None and not math.isnan(fwd) and math.isfinite(fwd)
    bwd_ok = bwd is not None and not math.isnan(bwd) and math.isfinite(bwd)
    if fwd_ok and bwd_ok:
        if method == "forward":
            return [fwd, (fwd + 180) % 360]
        if method == "backward":
            return [(bwd + 180) % 360, bwd]
        # method == "both": how far `bwd - fwd` is from the ideal 180,
        # folded into (-180, 180].
        excess = ((bwd - fwd - 180 + 540) % 360) - 180
        adjustment = excess / 2
        return [(fwd + adjustment) % 360, (bwd - adjustment) % 360]
    elif fwd_ok:
        return [fwd, (fwd + 180) % 360]
    elif bwd_ok:
        return [(bwd + 180) % 360, bwd]
    else:
        return []


def _split_angle(bearings: Dict[str, List[float]]) -> Optional[float]:
    """Computes the widest-gap split boundary `_widest_gap_split` bisects a stop's bearings at.

    Split out on its own so callers that need the boundary itself (e.g.
    `maps.conflict_map`, to show *why* a stop got the direction_id it did)
    can get it without duplicating this computation.

    Args:
        bearings: `{shape_id: [angles, ...]}` -- every shape's antipodal
            bearing pair(s) observed at one stop, in degrees from north,
            as produced by `_reconcile_fwd_bwd`.

    Returns:
        The split angle in degrees from north, such that bin 0 is the
        half-circle `[split_angle, split_angle + 180)` and bin 1 is
        `[split_angle + 180, split_angle + 360)`. `None` when there's at
        most one distinct bearing across all shapes (nothing to split).
    """
    all_points = [round(angle, 9) for angles in bearings.values() for angle in angles]
    unique_bearings = sorted(set(all_points))
    if len(unique_bearings) <= 1:
        return None

    n = len(unique_bearings)
    gaps = []
    for i in range(n):
        start = unique_bearings[i]
        end = unique_bearings[(i + 1) % n]
        gap = (end - start) % 360
        if gap == 0:
            gap = 360.0
        gaps.append((gap, start))
    widest_gap, gap_start = max(gaps, key=lambda item: item[0])
    return (gap_start + widest_gap / 2) % 360


def _widest_gap_split(bearings: Dict[str, List[float]]) -> Dict[str, int]:
    """Clusters a stop's per-shape bearings into two local direction bins.

    Finds the widest circular gap between the distinct observed bearings
    and splits at its midpoint -- the same "widest separation angle" idea
    `analysis/stops.py` uses, but applied to *deduplicated* per-shape
    bearings rather than per-departure-instance rows. That dedup matters:
    clustering on the raw per-departure rows makes the widest-gap tie-break
    depend on how many scheduled departures each shape happens to have,
    which is an unrelated scheduling detail, not a geometric one, and can
    flip the result for two routes with identical geometry but different
    headways.

    Each shape contributes the (up to) two forward/backward-forced-180
    points `_reconcile_fwd_bwd` produced for it, not a single value: a
    shape's own antipodal pair fills in the far side of the circle from
    its own bearing, so a widest-gap computation over all shapes at a stop
    always has points on both sides of the circle to work with. That's
    what lets it find the genuine gap between two real direction clusters,
    rather than the (irrelevant) tiny gap between two near-identical
    bearings on the same side.

    Args:
        bearings: `{shape_id: [angles, ...]}` -- every shape's antipodal
            bearing pair(s), as produced by `_reconcile_fwd_bwd`, observed
            at one stop, in degrees from north.

    Returns:
        `{shape_id: 0 or 1}`. Bin numbers are only meaningful *within this
        one stop*; they carry no relationship to numbering at any other
        stop, which is exactly why `Shapes._assign_direction_ids_for_route`
        has to reconcile them across stops rather than using them
        directly.
    """
    split_angle = _split_angle(bearings)
    if split_angle is None:
        return {shape_id: 0 for shape_id in bearings}

    def bin_of(angle: float) -> int:
        return 0 if ((angle - split_angle + 360) % 360) < 180 else 1

    result: Dict[str, int] = {}
    for shape_id, angles in bearings.items():
        bins = [bin_of(a) for a in angles]
        # A shape's own forward/backward points are forced 180 apart, so
        # they always land in different bins by construction -- take the
        # forward (first) one, which is what we actually care about.
        result[shape_id] = bins[0]
    return result
