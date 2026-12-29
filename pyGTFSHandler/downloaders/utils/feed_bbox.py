"""The bounding box of a feed's stops, saved next to every feed, so which feeds touch an area is known without opening them.

Every downloaded feed gets a small ``feed_bbox.json`` (inside its folder) or ``<name>.zip.bbox.json`` (next to its zip) with the box of its stops, the box of the
bulk of them (the outer 0.5 % each side left out: a feed with one stop at a wrong place keeps a usable box) and the number of valid stops. ``download_feeds`` writes it
for every feed it returns; ``write_feed_bbox`` does the same for feeds already on disk and ``feeds_in_bbox`` finds the feeds of a folder whose box meets an area.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import zipfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

SIDECAR = "feed_bbox.json"


def _sidecar(path: str) -> str:
    return os.path.join(path, SIDECAR) if os.path.isdir(path) else path + ".bbox.json"


def _read_stops(path: str):
    """Yield (lon, lat) of the stops of a feed folder or zip (stops.txt)."""
    if os.path.isdir(path):
        f = os.path.join(path, "stops.txt")
        if not os.path.isfile(f):
            return
        fh = open(f, "r", encoding="utf-8-sig", errors="replace", newline="")
    else:
        zf = zipfile.ZipFile(path)
        names = [n for n in zf.namelist() if n.lower().endswith("stops.txt")]
        if not names:
            return
        fh = io.TextIOWrapper(zf.open(min(names, key=len)), encoding="utf-8-sig", errors="replace", newline="")
    with fh:
        for row in csv.DictReader(fh):
            try:
                lat, lon = float(row.get("stop_lat", "")), float(row.get("stop_lon", ""))
            except (TypeError, ValueError):
                continue
            if -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0):
                yield lon, lat


def stops_bbox(path: str) -> Optional[Dict]:
    """The box of the stops of a feed (folder or zip): ``{bbox, bbox_core, n_stops}`` with boxes as [min_lon, min_lat, max_lon, max_lat]; None without valid stops."""
    xs: List[float] = []
    ys: List[float] = []
    for lon, lat in _read_stops(path):
        xs.append(lon)
        ys.append(lat)
    if not xs:
        return None
    n = len(xs)
    sx, sy = sorted(xs), sorted(ys)
    k = int(n * 0.005)
    return {
        "bbox": [sx[0], sy[0], sx[-1], sy[-1]],
        "bbox_core": [sx[k], sy[k], sx[n - 1 - k], sy[n - 1 - k]],
        "n_stops": n,
    }


def write_feed_bbox(path: str, overwrite: bool = False) -> Optional[Dict]:
    """Save the box of the stops of a feed next to it (and return it); an existing file is kept unless ``overwrite``."""
    side = _sidecar(path)
    if os.path.isfile(side) and not overwrite:
        try:
            with open(side) as f:
                return json.load(f)
        except Exception:
            pass
    try:
        meta = stops_bbox(path)
    except Exception as e:  # unreadable feed: no file, the feed is reported by the caller's own checks
        logger.warning(f"No stop box for '{path}': {e}")
        return None
    if meta is None:
        return None
    with open(side, "w") as f:
        json.dump(meta, f)
    return meta


def read_feed_bbox(path: str) -> Optional[Dict]:
    """The saved box of a feed (None when there is none)."""
    try:
        with open(_sidecar(path)) as f:
            return json.load(f)
    except Exception:
        return None


def feed_touches_area(path: str, area: BaseGeometry, exact: bool = True) -> bool:
    """Whether a feed has stops in ``area`` (a shapely geometry in lon/lat). The saved box (written first when missing) answers the clear cases; for a feed whose box meets the
    area's box but may not reach the area itself (a nationwide or intercity feed) the stops are tested one by one when ``exact``."""
    meta = read_feed_bbox(path) or write_feed_bbox(path)
    if not meta:
        return False
    x0, y0, x1, y1 = area.bounds
    b = meta["bbox"]
    if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
        return False
    if not exact:
        return True
    import numpy as np
    import shapely

    pts = list(_read_stops(path))
    if not pts:
        return False
    xy = np.asarray(pts)
    return bool(shapely.contains_xy(area, xy[:, 0], xy[:, 1]).any())


def feeds_in_bbox(root: str, box: Sequence[float], core: bool = False) -> List[str]:
    """The feeds under ``root`` (folders with a saved box, zips with a ``.bbox.json``) whose stop box meets ``box`` = [min_lon, min_lat, max_lon, max_lat]; ``core`` uses the box of the bulk of the stops."""
    out: List[str] = []
    key = "bbox_core" if core else "bbox"
    for d, dirs, files in os.walk(root):
        for fn in files:
            if fn == SIDECAR:
                p = d
            elif fn.endswith(".zip.bbox.json"):
                p = os.path.join(d, fn[: -len(".bbox.json")])
            else:
                continue
            m = read_feed_bbox(p)
            if m and not (m[key][2] < box[0] or m[key][0] > box[2] or m[key][3] < box[1] or m[key][1] > box[3]):
                out.append(p)
    return sorted(out)
