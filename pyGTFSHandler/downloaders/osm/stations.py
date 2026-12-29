"""Reads the stations, stops and bus lines of ``.osm.pbf`` extracts with pyosmium (the ``osm`` extra)."""
from __future__ import annotations

from typing import Iterable, Optional, Tuple, Union

import geopandas as gpd
import pandas as pd
import shapely
from pygeofeatures.osm import download_geofabrik

#: modes of a station, the heaviest first
MODES = ("rail", "metro", "light_rail", "tram", "ferry", "bus")
#: ``route`` values of a line of buses
BUS_ROUTES = ("bus", "trolleybus")
COLUMNS = ["osm_id", "osm_type", "mode", "kind", "name", "ref", "operator", "network", "lat", "lon"]


def _paths(extracts) -> list:
    return [str(extracts)] if isinstance(extracts, str) or hasattr(extracts, "__fspath__") else [str(p) for p in extracts]


def station_mode(tags: dict) -> Optional[str]:
    """The mode of a station or stop from its tags (one of ``MODES``); None for anything else and for stations out of use.

    Args:
        tags: ``get(key)`` gives the value of a tag or None.
    """
    rail, pt = tags.get("railway"), tags.get("public_transport")
    if rail in ("station", "halt"):
        kind = tags.get("station")
        if kind == "subway" or (kind is None and tags.get("subway") == "yes" and tags.get("train") != "yes"):
            return "metro"
        if kind == "light_rail" or (kind is None and tags.get("light_rail") == "yes" and tags.get("train") != "yes"):
            return "light_rail"
        return None if kind in ("funicular", "miniature") else "rail"
    if rail == "tram_stop":
        return "tram"
    if tags.get("amenity") == "ferry_terminal":
        return "ferry"
    if tags.get("highway") == "bus_stop" or tags.get("amenity") == "bus_station" or (pt == "platform" and tags.get("bus") == "yes"):
        return "bus"
    if pt == "station":
        for key, mode in (("train", "rail"), ("subway", "metro"), ("light_rail", "light_rail"), ("tram", "tram")):
            if tags.get(key) == "yes":
                return mode
    return None


def load_stations(extracts: Union[str, Iterable], aoi: Optional[gpd.GeoDataFrame] = None, modes: Iterable[str] = MODES) -> gpd.GeoDataFrame:
    """The stations and stops of one or several extracts, one row per OSM object.

    A station drawn as an area is a row at the centre of its outline. A large station may appear more than once: as the node of the station, as its building and as the platforms of its trams.

    Args:
        extracts: ``.osm.pbf`` file, or several (an object that two of them hold counts once).
        aoi: Keep those inside this area; None = the whole file.
        modes: Modes to keep (``MODES``).

    Returns:
        ``COLUMNS`` (``kind``: the value of the tag that makes it a station) and the point ``geometry`` (EPSG:4326).
    """
    import osmium

    wanted, rows = set(modes), {}
    keys = osmium.filter.KeyFilter("railway", "public_transport", "highway", "amenity")
    for f in _paths(extracts):
        for o in osmium.FileProcessor(f, osmium.osm.NODE).with_filter(keys):
            mode = station_mode(o.tags)
            if mode in wanted:
                rows[("node", o.id)] = _row(o, "node", mode, o.location.lat, o.location.lon)
        areas = {}
        for o in osmium.FileProcessor(f, osmium.osm.WAY).with_filter(keys):
            mode = station_mode(o.tags)
            if mode in wanted:
                areas[o.id] = (_row(o, "way", mode, None, None), [n.ref for n in o.nodes])
        if areas:
            need = {n for _, nodes in areas.values() for n in nodes}
            at = {o.id: (o.location.lat, o.location.lon) for o in osmium.FileProcessor(f, osmium.osm.NODE).with_filter(osmium.filter.IdFilter(need))}
            for i, (row, nodes) in areas.items():
                xy = [at[n] for n in dict.fromkeys(nodes) if n in at]
                if xy:
                    row["lat"], row["lon"] = ((min(v) + max(v)) / 2 for v in zip(*xy))
                    rows[("way", i)] = row
    t = pd.DataFrame(list(rows.values()), columns=COLUMNS)
    g = gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t["lon"], t["lat"]), crs=4326)
    if aoi is not None and len(g):
        area = aoi.to_crs(4326).union_all()
        shapely.prepare(area)
        g = g[shapely.contains_xy(area, g["lon"].to_numpy(float), g["lat"].to_numpy(float))].reset_index(drop=True)
    return g


def _row(o, osm_type: str, mode: str, lat, lon) -> dict:
    t = o.tags
    kind = next((t.get(k) for k in ("railway", "amenity", "highway", "public_transport") if t.get(k)), "")
    return {"osm_id": o.id, "osm_type": osm_type, "mode": mode, "kind": kind, **{k: t.get(k, "") for k in ("name", "ref", "operator", "network")}, "lat": lat, "lon": lon}


def download_stations(aoi: gpd.GeoDataFrame, output_folder: Optional[str] = None, modes: Iterable[str] = MODES) -> gpd.GeoDataFrame:
    """`load_stations` of the smallest Geofabrik extract that covers ``aoi``, downloaded when it is not in the folder yet (default: the ``osm`` folder of the shared cache).

    Args:
        aoi: The area.
        output_folder: Where the extract is kept.
        modes: Modes to keep.

    Returns:
        As `load_stations`.
    """
    return load_stations(download_geofabrik(aoi, output_folder), aoi, modes)


def load_bus_lines(extracts: Union[str, Iterable]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(stops [id, lat, lon], calls [line, stop])`` of the extracts; an object that several of them hold counts once.

    Stops are ``highway=bus_stop`` and platforms for buses; a line is a relation ``type=route`` and its stops those of its members that are stops.

    Args:
        extracts: ``.osm.pbf`` file, or several.
    """
    import osmium

    stops, calls = {}, set()
    for f in _paths(extracts):
        for o in osmium.FileProcessor(f, osmium.osm.NODE | osmium.osm.RELATION).with_filter(osmium.filter.KeyFilter("highway", "public_transport", "route")):
            t = o.tags
            if o.is_node():
                if t.get("highway") == "bus_stop" or (t.get("public_transport") == "platform" and t.get("bus") == "yes"):
                    stops[o.id] = (o.location.lat, o.location.lon)
            elif t.get("type") == "route" and t.get("route") in BUS_ROUTES:
                calls.update((o.id, m.ref) for m in o.members if m.type == "n")
    s = pd.DataFrame([(i, *x) for i, x in stops.items()], columns=["id", "lat", "lon"])
    c = pd.DataFrame(sorted(calls), columns=["line", "stop"])
    return s, c[c["stop"].isin(stops)].reset_index(drop=True)
