# -*- coding: utf-8 -*-
"""Matplotlib figures used by the `examples/*.ipynb` notebooks.

See `pyGTFSHandler.plots` for why these live here instead of inline in
the notebooks. Each function draws one figure/panel from already-computed
data; none of them touch a `Feed` or read a GTFS file.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from ..utils.colors import CB_BLACK, CB_PURPLE, CB_SKY, CB_YELLOW
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # annotations only
    import os
    from pathlib import Path
    from matplotlib.axes import Axes


def bearing_xy(deg: float) -> tuple[float, float]:
    """Unit-circle `(x, y)` for a compass bearing (degrees from north).

    Args:
        deg: Bearing in degrees from north.

    Returns:
        ``(x, y)`` on the unit circle.
    """
    rad = math.radians(deg)
    return math.sin(rad), math.cos(rad)


def compute_headway(departures: list, start: float, end: float) -> float:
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


def plot_network(ax: Axes, stop_coords: dict[str, tuple[float, float]], branches: list, title: str, lower_labels: Sequence[str]=frozenset(), legend: bool=True, alpha: float=0.85, linewidth: int=3, lane_offset: float=0.0) -> None:
    """Draw coloured stop paths with a labelled dot per stop.

    Args:
        ax: Matplotlib axes.
        stop_coords: ``{stop_id: (x, y)}``.
        branches: ``[(stop path, colour, label or None), ...]``.
        title: Panel title.
        lower_labels: Stops labelled below their dot.
        legend: Draw a legend.
        alpha: Line opacity.
        linewidth: Line width.
        lane_offset: Sideways offset between branches, so shared segments stay visible.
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


def plot_headway_bar(ax: Axes, labels: Sequence[str], values: list, colors: list, title: str, ylabel: str="headway (min)", ylim: float | tuple | None = None, fmt: str="{:.1f}") -> None:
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


def plot_sector_split(ax: Axes, bearings_by_label: str, colors_by_label: str, split: float, n_divisions: int, title: str, show_labels: bool=False, arrow_scale: float=1.3, legend: bool=False, legend_colors: dict | None = None) -> None:
    """Draw a compass split into ``2 * n_divisions`` sectors with one arrow per bearing.

    Args:
        ax: Matplotlib axes.
        bearings_by_label: ``{label: degrees}``.
        colors_by_label: ``{label: colour}``.
        split: Split angle in degrees.
        n_divisions: Sectors per half circle.
        title: Panel title.
        show_labels: Label the arrow tips.
        arrow_scale: Arrow length.
        legend: Draw a colour key.
        legend_colors: Key entries replacing ``colors_by_label``.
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


def plot_departure_timeline(ax: Axes, groups: list, title: str) -> None:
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


def write_shape_test_feed(directory: str | os.PathLike) -> "Path":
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
