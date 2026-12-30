"""Stops matched to dated stations (synthetic data)."""
import geopandas as gpd
import polars as pl
import shapely

from pyGTFSHandler.utils.stop_dates import existed_at, stop_dates, stop_mode

LAT, LON = 40.0, -3.0
M = 1 / 111_000  # degrees of latitude per metre


def _stations(*rows):
    """(name, mode, start, metres north, end)"""
    return gpd.GeoDataFrame(
        {"name": [r[0] for r in rows], "mode": [r[1] for r in rows], "start_date": [r[2] for r in rows], "end_date": [r[4] if len(r) > 4 else None for r in rows],
         "bound": ["exact" if r[2] else None for r in rows], "source": ["test"] * len(rows), "source_id": [str(i) for i in range(len(rows))],
         "disused": [False] * len(rows)},
        geometry=[shapely.Point(LON, LAT + r[3] * M) for r in rows], crs=4326)


def _stops(*rows):
    """(id, name, mode, metres north[, parent])"""
    return pl.DataFrame({"stop_id": [r[0] for r in rows], "stop_name": [r[1] for r in rows], "mode": [str(r[2]) for r in rows],
                         "stop_lat": [LAT + r[3] * M for r in rows], "stop_lon": [LON] * len(rows), "parent_station": [r[4] if len(r) > 4 else None for r in rows]})


def test_mode():
    assert [stop_mode(v) for v in ("metro", 1, "401", 109, 900, 700, 4, "x", None)] == ["metro", "metro", "metro", "rail", "tram", "bus", None, None, None]


def test_name_before_nearest_and_accents():
    table = _stations(("Otra", "metro", "1990", 10), ("Estación de Águilas", "metro", "2001-05-03", 250))
    out = stop_dates(_stops(("a", "AGUILAS", 1, 0)), stations=[table])
    assert out.row(0, named=True)["opened"] == "2001-05-03" and out["match"][0] == "name"


def test_mode_of_a_shared_station():
    table = _stations(("Sol", "rail", "2009-06-27", 0), ("Sol", "metro", "1919-10-17", 0))
    out = stop_dates(_stops(("r", "Sol", 2, 0), ("m", "Sol", 1, 0), ("f", "Sol", 4, 0)), stations=[table])
    assert out["opened"].to_list() == ["2009-06-27", "1919-10-17", None]
    assert out["stop_id"].to_list() == ["r", "m", "f"]


def test_near_far_and_undated():
    table = _stations(("X", "tram", "2007", 0))
    out = stop_dates(_stops(("near", "Y", 0, 30), ("far", "Y", 0, 80)), stations=[table])
    assert out["match"].to_list() == ["near", None]
    # the undated namesake is the station of the stop: a dated neighbour is not taken
    out = stop_dates(_stops(("a", "Y", 0, 0)), stations=[_stations(("Y", "tram", None, 40), ("Z", "tram", "1990", 0))])
    assert out["opened"].to_list() == [None]


def test_sources_closed_and_parent():
    first = _stations(("A", "metro", None, 0), ("B", "metro", "1900", 1000, "1950"))
    second = _stations(("A", "metro", "1999", 0))
    out = stop_dates(_stops(("p1", "A", 1, 0, "P"), ("p2", None, 1, 20, "P"), ("b", "B", 1, 1000)), stations=[first, second])
    assert out["opened"].to_list() == ["1999", "1999", None]


def test_road_for_bus():
    roads = gpd.GeoDataFrame({"start_date": ["2015"], "bound": ["exact"], "source_id": ["way/1"], "disused": [False]},
                             geometry=[shapely.LineString([(LON - 0.01, LAT), (LON + 0.01, LAT)])], crs=4326)
    out = stop_dates(_stops(("b", "B", 3, 5), ("m", "M", 1, 5)), stations=[], roads=roads)
    assert out["match"].to_list() == ["road", None] and out["bound"][0] == "lower"
    assert existed_at(out, "2010-01-01").to_list() == [False, None]
    assert existed_at(out, "2020-01-01").to_list() == [None, None]


def test_existed_unknown_stays_unknown():
    table = _stations(("A", "rail", "2018", 0), ("B", "rail", "2001-02-03", 2000))
    out = stop_dates(_stops(("a", "A", 2, 0), ("b", "B", 2, 2000), ("c", "C", 2, 9000)), stations=[table])
    assert existed_at(out, "2018-06-01").to_list() == [None, True, None]
    assert existed_at(out, "2000-01-01").to_list() == [False, False, None]


def test_empty():
    out = stop_dates(_stops(("a", "A", 4, 0)), stations=[])
    assert out.height == 1 and out["opened"][0] is None
