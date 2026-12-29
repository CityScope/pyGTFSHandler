"""Stations, stops and lines of OpenStreetMap: what is mapped in a place, to compare with the feeds or to complete them.

    from pyGTFSHandler.downloaders.osm import download_stations, load_stations, load_bus_lines
    stations = download_stations(aoi)                                  # railway, metro and tram stations and bus stops of an area, from the smallest Geofabrik extract that covers it
    stations = load_stations("massachusetts.osm.pbf", aoi)             # or from a file on disk
    stops, calls = load_bus_lines(["spain.osm.pbf", "ceuta.osm.pbf"])   # bus stops, and which lines call at them

Route relations with their operator and frequency: ``downloaders.utils.osm_extract.OsmData``. Tracks: ``pygeofeatures.transport.railways.worldwide.osm``.
"""
from .stations import MODES, download_stations, load_bus_lines, load_stations

__all__ = ["MODES", "download_stations", "load_bus_lines", "load_stations"]
