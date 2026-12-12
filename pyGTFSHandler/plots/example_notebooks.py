# -*- coding: utf-8 -*-
"""Matplotlib figures used by the `examples/*.ipynb` notebooks.

See `pyGTFSHandler.plots` for why these live here instead of inline in
the notebooks. Each function draws one figure/panel from already-computed
data; none of them touch a `Feed` or read a GTFS file.
"""

import math

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from ..utils.colors import CB_BLACK, CB_BLUE, CB_PURPLE, CB_SKY, CB_VERMILLION, CB_YELLOW
from typing import Sequence


def bearing_xy(deg):
    """Unit-circle `(x, y)` for a compass bearing (degrees from north).

    Args:
        deg: Bearing in degrees from north.

    Returns:
        ``(x, y)`` on the unit circle.
    """
    rad = math.radians(deg)
    return math.sin(rad), math.cos(rad)


def compute_headway(departures, start, end):
    """The library's own headway formula, reproduced standalone for the
    notebooks' worked examples -- see `analysis/stops.py`'s
    `get_headway_at_stops` for the real, integrated implementation.

    Args:
        departures: Departure times (seconds).
        start: Window start (seconds).
        end: Window end (seconds).

    Returns:
        Headway in seconds.
    """
    d = np.sort(np.asarray(departures, dtype=float))
    g0 = (d[0] - start) + (end - d[-1])
    gaps = np.diff(d)
    return (g0 ** 2 + np.sum(gaps ** 2)) / (end - start)


def plot_network(ax, stop_coords, branches, title, lower_labels: Sequence[str]=frozenset(), legend: bool=True, alpha: float=0.85, linewidth: int=3, lane_offset: float=0.0) -> None:
    """Draws one or more colored polylines through `stop_coords`, with a
    black dot + label at every stop. `branches`: `[(stop_id_path, color,
    label_or_None), ...]`. `lower_labels`: stop_ids whose label should be
    drawn below (rather than above) the point, for stops on a branch that
    dips below the trunk line.

    `lane_offset` (in the same units as `stop_coords`, e.g. degrees):
    when nonzero, each branch's line is nudged perpendicular to its own
    direction of travel by a per-branch amount -- otherwise two branches
    that traverse the exact same physical segment (e.g. a shape and its
    exact reverse) draw exactly on top of one another, and only the
    topmost color is ever visible.

    Args:
        ax: Matplotlib axes.
        stop_coords: ``{stop_id: (x, y)}``.
        branches: ``[(stop path, colour, label or None), ...]``.
        title: Panel title.
        lower_labels: Stops labelled below their dot.
        legend: Draw a legend.
        alpha: Line opacity.
        linewidth: Line width.
        lane_offset: Sideways offset between branches sharing a segment.
    """
    n = len(branches)
    for branch_idx, (path, color, label) in enumerate(branches):
        xs = [stop_coords[s][0] for s in path]
        ys = [stop_coords[s][1] for s in path]
        if lane_offset:
            lane = branch_idx - (n - 1) / 2
            oxs, oys = [], []
            for i in range(len(xs)):
                dx = xs[min(i + 1, len(xs) - 1)] - xs[max(i - 1, 0)]
                dy = ys[min(i + 1, len(ys) - 1)] - ys[max(i - 1, 0)]
                seg_len = math.hypot(dx, dy) or 1.0
                perp_x, perp_y = -dy / seg_len, dx / seg_len
                oxs.append(xs[i] + perp_x * lane_offset * lane)
                oys.append(ys[i] + perp_y * lane_offset * lane)
            xs, ys = oxs, oys
        ax.plot(xs, ys, "-", color=color, linewidth=linewidth, solid_capstyle="round", label=label, zorder=2, alpha=alpha)

    seen = set()
    for path, _color, _label in branches:
        for sid in path:
            if sid in seen:
                continue
            seen.add(sid)
            lon, lat = stop_coords[sid]
            ax.scatter([lon], [lat], color=CB_BLACK, s=50, zorder=3)
            below = sid in lower_labels
            dy = -14 if below else 9
            va = "top" if below else "bottom"
            ax.annotate(sid, (lon, lat), textcoords="offset points", xytext=(0, dy), fontsize=10, fontweight="bold", ha="center", va=va)

    # Stop labels are drawn via `ax.annotate(..., textcoords="offset
    # points")`, which (like arrows) isn't included in matplotlib's
    # autoscale -- without an explicit margin, a stop near the data's own
    # top/bottom edge gets its label silently clipped at the axes border.
    all_lons = [lon for lon, _ in stop_coords.values()]
    all_lats = [lat for _, lat in stop_coords.values()]
    margin_lon = (max(all_lons) - min(all_lons)) * 0.12 or 0.001
    margin_lat = (max(all_lats) - min(all_lats)) * 0.12 or 0.001
    ax.set_xlim(min(all_lons) - margin_lon, max(all_lons) + margin_lon)
    ax.set_ylim(min(all_lats) - margin_lat, max(all_lats) + margin_lat)

    ax.set_title(title, fontsize=13)
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_aspect("equal")
    if legend and any(label for _, _, label in branches):
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)


def plot_headway_bar(ax, labels: Sequence[str], values, colors, title, ylabel: str="headway (min)", ylim=None, fmt: str="{:.1f}") -> None:
    """A simple annotated bar chart -- one bar per (label, value, color).

    Args:
        ax: Matplotlib axes.
        labels: Bar labels.
        values: Bar values.
        colors: Bar colours.
        title: Panel title.
        ylabel: Y axis label.
        ylim: Optional ``(min, max)`` of the y axis.
        fmt: Format of the value labels.
    """
    bars = ax.bar(labels, values, color=colors, width=0.55)
    for b, v in zip(bars, values):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), textcoords="offset points", xytext=(0, 4), ha="center", fontweight="bold", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_bearing_correction(fig, ax, bearings_by_shape, shape_colors, reconcile_fn) -> None:
    """One compass circle: every shape's raw `(fwd, bwd)` bearings (faint,
    dashed) and the same after `reconcile_fn` (`_reconcile_fwd_bwd`) forces
    them exactly 180 degrees apart (bold, solid) -- overlaid so the
    correction's effect (or lack of one) is visible directly, rather than
    split across two separate circles. `bearings_by_shape`: `{shape_id:
    (fwd, bwd)}`.

    Args:
        fig: Matplotlib figure.
        ax: Matplotlib axes.
        bearings_by_shape: ``{shape_id: (forward, backward)}`` in degrees.
        shape_colors: ``{shape_id: colour}``.
        reconcile_fn: Function forcing a pair 180 degrees apart.
    """
    circle = plt.Circle((0, 0), 1, fill=False, color="lightgray", linewidth=1)
    ax.add_patch(circle)

    for shape_id, (fwd_raw, bwd_raw) in bearings_by_shape.items():
        color = shape_colors[shape_id]
        fwd, bwd = reconcile_fn(fwd_raw, bwd_raw)

        for deg, style in [(fwd_raw, "raw"), (bwd_raw, "raw"), (fwd, "corrected"), (bwd, "corrected")]:
            x, y = bearing_xy(deg)
            if style == "raw":
                ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=1.3, alpha=0.4, linestyle="dashed"))
            else:
                ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
                ax.annotate(f"{deg:.0f}°", (x * 1.15, y * 1.15), color=color, ha="center", fontsize=9, fontweight="bold")

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")

    handles = [plt.Line2D([0], [0], color=color, lw=2.5, label=shape_id) for shape_id, color in shape_colors.items()]
    handles += [
        plt.Line2D([0], [0], color="gray", lw=1.3, alpha=0.4, linestyle="dashed", label="raw"),
        plt.Line2D([0], [0], color="gray", lw=2.5, label="corrected"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.04))


def plot_widest_gap_circle(ax, corrected_by_shape, split, shape_colors, bin_color=None) -> None:
    """One compass circle: every shape's corrected `(fwd, bwd)` pair as
    arrows, the widest-gap `split` boundary as a dashed diameter, and the
    two resulting half-circles shaded by bin.

    Args:
        ax: Matplotlib axes.
        corrected_by_shape: ``{shape_id: (forward, backward)}`` after correction.
        split: Split angle in degrees.
        shape_colors: ``{shape_id: colour}``.
        bin_color: ``{bin: colour}`` of the two half circles.
    """
    bin_color = bin_color or {0: CB_SKY, 1: CB_VERMILLION}
    circle = plt.Circle((0, 0), 1, fill=False, color="lightgray", linewidth=1)
    ax.add_patch(circle)

    split_rad = math.radians(split)
    for b in (0, 1):
        t0 = split_rad if b == 0 else split_rad + math.pi
        t1 = t0 + math.pi
        arc = np.linspace(t0, t1, 100)
        xs = np.concatenate([[0], np.sin(arc), [0]])
        ys = np.concatenate([[0], np.cos(arc), [0]])
        ax.fill(xs, ys, color=bin_color[b], alpha=0.15, zorder=0)

    for shape_id, angles in corrected_by_shape.items():
        color = shape_colors[shape_id]
        for a in angles:
            x, y = bearing_xy(a)
            ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
            ax.scatter([x], [y], color=color, s=70, zorder=4, edgecolor="white")

    sx, sy = bearing_xy(split)
    ax.plot([-sx * 1.3, sx * 1.3], [-sy * 1.3, sy * 1.3], "--", color=CB_BLACK, linewidth=1.5, zorder=1)
    ax.annotate(f"split = {split:.0f}°", (sx * 1.35, sy * 1.35), ha="center", fontsize=10, fontweight="bold")

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=10, label=shape_id) for shape_id, color in shape_colors.items()]
    handles += [mpatches.Patch(color=bin_color[0], alpha=0.3, label="bin 0"), mpatches.Patch(color=bin_color[1], alpha=0.3, label="bin 1")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.axis("off")


def plot_widest_gap_compass(ax, bearings_by_shape, title, split_fn, bins_fn) -> None:
    """A compass circle (N/E/S/W-labeled) with the widest-gap split
    boundary shaded, every shape's bearing(s) plotted and colored by its
    bin, and a small per-shape legend of exact bearings listed below the
    circle (rather than as inline point labels, which collide when two
    shapes are a fraction of a degree apart -- the whole point of the
    "spurious split" case this is built for).

    `bearings_by_shape`: `{shape_id: [angle_degrees, ...]}`.
    `split_fn`/`bins_fn`: the widest-gap split/bin functions to apply
    (`models.shapes._split_angle` / `_widest_gap_split`).

    Args:
        ax: Matplotlib axes.
        bearings_by_shape: ``{shape_id: [degrees, ...]}``.
        title: Panel title.
        split_fn: Function returning the split angle of a list of bearings.
        bins_fn: Function returning the bin of each bearing.
    """
    bins = bins_fn(bearings_by_shape)
    split = split_fn(bearings_by_shape)
    colors = {0: CB_BLUE, 1: CB_VERMILLION}

    if split is not None:
        wedge0 = mpatches.Wedge((0, 0), 1, 90 - split, 90 - split + 180, facecolor=colors[0], alpha=0.10, zorder=0)
        wedge1 = mpatches.Wedge((0, 0), 1, 90 - split - 180, 90 - split, facecolor=colors[1], alpha=0.10, zorder=0)
        ax.add_patch(wedge0)
        ax.add_patch(wedge1)
        for boundary_deg in (split, split + 180):
            bx, by = bearing_xy(boundary_deg)
            ax.plot([-bx, bx], [-by, by], color="gray", linestyle="--", linewidth=1, zorder=1)

    circle = plt.Circle((0, 0), 1, fill=False, color="lightgray", linewidth=1, zorder=1)
    ax.add_patch(circle)

    for compass_deg, label in [(0, "N"), (90, "E"), (180, "S"), (270, "W")]:
        cx, cy = bearing_xy(compass_deg)
        ax.text(cx * 1.18, cy * 1.18, label, color="darkgray", fontsize=8, ha="center", va="center", zorder=1)

    legend_lines = []
    for shape_id, angles in bearings_by_shape.items():
        b = bins[shape_id]
        for deg in angles:
            x, y = bearing_xy(deg)
            ax.scatter([x], [y], color=colors[b], s=80, zorder=3, edgecolor="white", linewidth=0.7)
        deg_strs = "/".join(f"{d:.1f}°" for d in angles)
        legend_lines.append((shape_id, deg_strs, colors[b]))

    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4 - 0.16 * len(legend_lines), 1.4)
    ax.set_title(title, fontsize=10)
    ax.axis("off")

    y0 = -1.55
    for i, (shape_id, deg_strs, color) in enumerate(legend_lines):
        ax.text(-1.35, y0 - i * 0.16, f"● {shape_id}: {deg_strs}", color=color, fontsize=7.5, va="top", ha="left")


def plot_sector_split(ax, bearings_by_label: str, colors_by_label: str, split, n_divisions: int, title, show_labels: bool=False, arrow_scale: float=1.3, legend: bool=False, direction_ids=None, legend_colors=None) -> None:
    """One compass circle divided into `2*n_divisions` shaded sectors,
    with one arrow per `(label, bearing_degrees)` in `bearings_by_label`.

    Two labels landing on (nearly) the same bearing -- e.g. a shape and
    its exact reverse, which always produce the identical corrected
    bearing *pair*, just forward/backward swapped -- are staggered to
    different radii so both stay visible, rather than one silently
    hiding the other.

    `legend`: draws a color key below the circle, from `legend_colors`
    if given (one entry per logical group, e.g. per shape_id) or from
    `colors_by_label` otherwise (one entry per point -- noisier when
    `bearings_by_label` has multiple points per shape).
    `direction_ids`: optional `{label: id}` (e.g. each shape's resulting
    `direction_id`/sector) -- when given, printed as a line of text below
    the circle (and below the legend, if both are shown).

    Args:
        ax: Matplotlib axes.
        bearings_by_label: ``{label: bearing}`` in degrees.
        colors_by_label: ``{label: colour}``.
        split: Split angle in degrees.
        n_divisions: Number of direction bins (2 x sectors).
        title: Panel title.
        show_labels: Write the labels at the arrow tips.
        arrow_scale: Arrow length.
        legend: Draw a legend.
        direction_ids: Optional ``{label: direction id}`` shown in the legend.
        legend_colors: Optional legend colours.
    """
    n_sectors = 2 * n_divisions
    boundary = split + (90 / n_divisions if n_divisions % 2 == 0 else 0)
    sector_colors = [CB_SKY, CB_PURPLE, CB_YELLOW, CB_BLACK]

    for i in range(n_sectors):
        t0 = math.radians(boundary + i * 360 / n_sectors)
        t1 = math.radians(boundary + (i + 1) * 360 / n_sectors)
        arc = np.linspace(t0, t1, 60)
        xs = np.concatenate([[0], np.sin(arc), [0]])
        ys = np.concatenate([[0], np.cos(arc), [0]])
        ax.fill(xs, ys, color=sector_colors[i % len(sector_colors)], alpha=0.25, zorder=0)

    circle = plt.Circle((0, 0), 1, fill=False, color="lightgray", linewidth=1)
    ax.add_patch(circle)

    # Stagger radii for labels sharing (nearly) the same angle: each new
    # label landing in an existing angle group gets the *next* radius
    # down, not the same one as whoever's already there.
    radius_by_label = {}
    group_reps = []  # representative angle of each group seen so far
    group_counts = []  # how many labels already assigned in that group
    for label, angle in bearings_by_label.items():
        group = next((i for i, a in enumerate(group_reps) if abs(((angle - a + 180) % 360) - 180) < 0.5), None)
        if group is None:
            group_reps.append(angle)
            group_counts.append(0)
            group = len(group_reps) - 1
        radius_by_label[label] = 1.0 - 0.18 * group_counts[group]
        group_counts[group] += 1

    for label, angle in bearings_by_label.items():
        r = radius_by_label[label]
        x, y = bearing_xy(angle)
        x, y = x * r, y * r
        color = colors_by_label[label]
        ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
        if show_labels:
            sector_id = int(((angle - boundary) % 360) * n_sectors // 360)
            ax.annotate(f"{label}\n(sector {sector_id})", (x * arrow_scale, y * arrow_scale), color=color, ha="center", fontsize=9, fontweight="bold")
        else:
            ax.scatter([x], [y], color=color, s=60, zorder=4, edgecolor="white")

    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.axis("off")
    ax.set_title(title, fontsize=11)

    y0 = -2.0
    if legend:
        legend_source = legend_colors if legend_colors is not None else colors_by_label
        handles = [plt.Line2D([0], [0], color=color, lw=2.5, label=label) for label, color in legend_source.items()]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, (y0 + 1.85) / 1.8), ncol=min(len(handles), 4), frameon=False, fontsize=8)
        y0 -= 0.2 * -(-len(handles) // 4)
    if direction_ids:
        text = "  ".join(f"{label}: {did}" for label, did in direction_ids.items())
        ax.text(0, y0, text, ha="center", va="top", fontsize=8.5)


def plot_split_line_network(ax, stop_coords, branches, split_by_stop, title, line_half_len: float=0.006) -> None:
    """The network (faint), with a dashed local direction-split line
    drawn through every stop that has one. `split_by_stop`: `{stop_id:
    split_angle_degrees_or_None}`.

    Args:
        ax: Matplotlib axes.
        stop_coords: ``{stop_id: (x, y)}``.
        branches: ``[(stop path, colour, label), ...]``.
        split_by_stop: ``{stop_id: split angle or None}``.
        title: Panel title.
        line_half_len: Half length of each split line.
    """
    for path, color, _label in branches:
        xs = [stop_coords[s][0] for s in path]
        ys = [stop_coords[s][1] for s in path]
        ax.plot(xs, ys, "-", color=color, linewidth=2.5, alpha=0.5, zorder=1)

    for stop_id, split_angle in split_by_stop.items():
        lon, lat = stop_coords[stop_id]
        ax.scatter([lon], [lat], color=CB_BLACK, s=50, zorder=3)
        ax.annotate(stop_id, (lon, lat), textcoords="offset points", xytext=(0, 9), fontsize=10, fontweight="bold", ha="center")
        if split_angle is None:
            continue
        rad = math.radians(split_angle)
        dx, dy = math.sin(rad) * line_half_len, math.cos(rad) * line_half_len
        ax.plot([lon - dx, lon + dx], [lat - dy, lat + dy], "--", color=CB_BLACK, linewidth=1.3, alpha=0.85, zorder=2)

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_aspect("equal")


def plot_mean_point_map(ax, stop_coords, branches, hub_id, mean_points, title, lower_labels: Sequence[str]=frozenset(), show_stop_labels: bool=True) -> None:
    """The network (faint) plus, from `hub_id`, a dashed arrow to each
    `(mean_lon, mean_lat)` in `mean_points` -- the average-remaining-point
    each `shape_direction` bearing at the hub actually points to.
    `mean_points`: `[(label, color, (lon, lat)), ...]`.

    `show_stop_labels=False` omits every non-hub stop's `Sx`-style text
    label (the dots themselves still show) -- useful once the
    mean-point arrows/legend already carry enough labeling on their own
    and the stop text would just add clutter.

    Args:
        ax: Matplotlib axes.
        stop_coords: ``{stop_id: (x, y)}``.
        branches: ``[(stop path, colour, label), ...]``.
        hub_id: The hub stop.
        mean_points: ``[(label, colour, (lon, lat)), ...]``.
        title: Panel title.
        lower_labels: Stops labelled below their dot.
        show_stop_labels: Label the non-hub stops.
    """
    for path, color, _label in branches:
        xs = [stop_coords[s][0] for s in path]
        ys = [stop_coords[s][1] for s in path]
        ax.plot(xs, ys, "-", color=color, linewidth=2.5, alpha=0.4, zorder=1)

    seen = set()
    for path, _color, _label in branches:
        for sid in path:
            if sid in seen:
                continue
            seen.add(sid)
            lon, lat = stop_coords[sid]
            ax.scatter([lon], [lat], color=CB_BLACK, s=40, zorder=3)
            if not show_stop_labels:
                continue
            below = sid in lower_labels
            dy = -14 if below else 8
            va = "top" if below else "bottom"
            ax.annotate(sid, (lon, lat), textcoords="offset points", xytext=(0, dy), fontsize=9, ha="center", va=va)

    hub_lon, hub_lat = stop_coords[hub_id]
    extent_lons = [lon for lon, _ in stop_coords.values()]
    extent_lats = [lat for _, lat in stop_coords.values()]
    for label, color, (mean_lon, mean_lat) in mean_points:
        ax.annotate("", xy=(mean_lon, mean_lat), xytext=(hub_lon, hub_lat), arrowprops=dict(arrowstyle="->", color=color, lw=2, linestyle="dashed"))
        ax.scatter([mean_lon], [mean_lat], marker="X", s=110, color=color, zorder=4, edgecolor="white", label=label)
        extent_lons.append(mean_lon)
        extent_lats.append(mean_lat)

    ax.scatter([hub_lon], [hub_lat], color=CB_VERMILLION, s=90, zorder=5)
    ax.annotate(hub_id, (hub_lon, hub_lat), textcoords="offset points", xytext=(-10, 8), fontsize=10, fontweight="bold")

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("lon")
    ax.set_ylabel("lat")
    ax.set_aspect("equal")
    # Stop/hub labels are drawn via `ax.annotate(..., textcoords="offset
    # points")`, which (like arrows) isn't included in matplotlib's
    # autoscale -- without an explicit margin, a stop near the data's own
    # top/bottom edge gets its label silently clipped at the axes border.
    margin_lon = (max(extent_lons) - min(extent_lons)) * 0.12 or 0.001
    margin_lat = (max(extent_lats) - min(extent_lats)) * 0.12 or 0.001
    ax.set_xlim(min(extent_lons) - margin_lon, max(extent_lons) + margin_lon)
    ax.set_ylim(min(extent_lats) - margin_lat, max(extent_lats) + margin_lat)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)


def plot_departure_timeline(ax, groups, title) -> None:
    """A compact horizontal timeline: one row of tick marks per `(label,
    color, departure_seconds, y_lo, y_hi)` in `groups`.

    Args:
        ax: Matplotlib axes.
        groups: ``[(label, colour, departure seconds, y_lo, y_hi), ...]``.
        title: Panel title.
    """
    y_labels, y_positions = [], []
    for label, color, departures, y_lo, y_hi in groups:
        for t in departures:
            ax.axvline(t / 60, color=color, linewidth=2, ymin=y_lo, ymax=y_hi)
        y_positions.append((y_lo + y_hi) / 2)
        y_labels.append(label)
    ax.set_yticks(y_positions, y_labels)
    ax.set_xlabel("minutes into the window")
    ax.set_title(title)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)


def _gtfs_folder(directory) -> "Path":
    """Create ``directory`` and return it as a ``Path``."""
    from pathlib import Path

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_table(out, name: str, rows: list) -> None:
    """Write ``rows`` (a list of dicts with the same keys) as the GTFS text file ``name`` in the folder ``out``."""
    import csv

    with open(out / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_shape_test_feed(directory) -> "Path":
    """Write the small "Y"-shaped synthetic feed (six stops, four frequency-based trips on one route) and return its folder.

    T1 and T3 run outbound (S1 towards S4 and S6); T2 and T4 are their exact reverse. S2 and S3 are visited by all four trips.

    Args:
        directory: Folder to create (and fill with the GTFS text files).

    Returns:
        The folder, ready for ``Feed(...)``.
    """
    out = _gtfs_folder(directory)
    coords = {"S1": (40.02, -3.69), "S2": (40.01, -3.71), "S3": (40.00, -3.70), "S4": (40.01, -3.695), "S5": (39.99, -3.70), "S6": (39.98, -3.70)}
    seqs = {"T1": "S1 S2 S3 S4", "T2": "S4 S3 S2 S1", "T3": "S1 S2 S3 S5 S6", "T4": "S6 S5 S3 S2 S1"}
    headway = {"T1": 600, "T2": 600, "T3": 900, "T4": 900}
    _write_table(out, "agency.txt", [{"agency_id": "A", "agency_name": "Example", "agency_url": "https://example.org", "agency_timezone": "UTC"}])
    _write_table(out, "calendar.txt", [{"service_id": "SVC", **{d: 1 for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")}, "start_date": "20240101", "end_date": "20261231"}])
    _write_table(out, "routes.txt", [{"route_id": "R1", "route_short_name": "L1", "route_long_name": "Shape Test Line", "route_type": 3}])
    _write_table(out, "stops.txt", [{"stop_id": k, "stop_name": f"Stop {k[1:]}", "stop_lat": v[0], "stop_lon": v[1]} for k, v in coords.items()])
    _write_table(out, "trips.txt", [{"route_id": "R1", "service_id": "SVC", "trip_id": t, "direction_id": 0 if t in ("T1", "T3") else 1} for t in seqs])
    _write_table(out, "stop_times.txt", [{"trip_id": t, "arrival_time": f"00:{2 * i:02d}:00", "departure_time": f"00:{2 * i:02d}:00", "stop_id": sid, "stop_sequence": i + 1}
                                         for t, seq in seqs.items() for i, sid in enumerate(seq.split())])
    _write_table(out, "frequencies.txt", [{"trip_id": t, "start_time": "07:00:00", "end_time": "09:00:00", "headway_secs": h, "exact_times": 0} for t, h in headway.items()])
    return out


def write_direction_issue_feed(directory) -> "Path":
    """Write the small synthetic feed that forces a real ``direction_id`` conflict (four trips on one route, stops S1-S9) and return its folder.

    T1 runs S1 to S7 along a straight line; T2 shares S1 and S2, detours north through S8 and S9 and comes back along S7, S6, S5; T3 and T4 are the
    reverse of T1 and T2. S2 and S6 are both four-trip stops that cannot be given one consistent direction.

    Args:
        directory: Folder to create (and fill with the GTFS text files).

    Returns:
        The folder, ready for ``Feed(...)``.
    """
    out = _gtfs_folder(directory)
    write = lambda name, rows: _write_table(out, name, rows)  # noqa: E731

    seqs = {"T1": "S1 S2 S3 S4 S5 S6 S7", "T2": "S1 S2 S8 S9 S7 S6 S5", "T3": "S7 S6 S5 S4 S3 S2 S1", "T4": "S5 S6 S7 S9 S8 S2 S1"}
    coords = {f"S{i + 1}": (0.0, float(i)) for i in range(7)} | {"S8": (1.0, 1.0), "S9": (1.0, 6.0)}
    write("agency.txt", [{"agency_id": "A", "agency_name": "Example", "agency_url": "https://example.org", "agency_timezone": "UTC"}])
    write("calendar.txt", [{"service_id": "SVC", **{d: 1 for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")}, "start_date": "20240101", "end_date": "20261231"}])
    write("routes.txt", [{"route_id": "R1", "route_short_name": "L1", "route_long_name": "Direction Issue Line", "route_type": 3}])
    write("stops.txt", [{"stop_id": k, "stop_name": f"Stop {k[1:]}", "stop_lat": v[0], "stop_lon": v[1]} for k, v in coords.items()])
    write("trips.txt", [{"route_id": "R1", "service_id": "SVC", "trip_id": t} for t in seqs])
    write("stop_times.txt", [{"trip_id": t, "arrival_time": f"00:{2 * i:02d}:00", "departure_time": f"00:{2 * i:02d}:00", "stop_id": sid, "stop_sequence": i + 1}
                             for t, seq in seqs.items() for i, sid in enumerate(seq.split())])
    write("frequencies.txt", [{"trip_id": t, "start_time": "07:00:00", "end_time": "09:00:00", "headway_secs": 600, "exact_times": 0} for t in seqs])
    return out
