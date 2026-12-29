import geopandas as gpd
import pytest
import shapely
from pyGTFSHandler.downloaders.osm import load_bus_lines, load_stations
from pyGTFSHandler.downloaders.osm.stations import station_mode

osmium = pytest.importorskip("osmium")

NODES = [(1, 0.0, 0.0, {"railway": "station", "name": "Central", "operator": "R"}), (2, 0.0, 0.01, {"railway": "station", "station": "subway"}), (3, 0.0, 0.02, {"railway": "tram_stop"}),
         (4, 0.0, 0.03, {"highway": "bus_stop"}), (5, 5.0, 5.0, {"public_transport": "platform", "bus": "yes"}), (6, 0.0, 0.04, {"disused:railway": "station"}),
         (10, 0.01, 0.0, {}), (11, 0.01, 0.02, {}), (12, 0.03, 0.02, {}), (13, 0.03, 0.0, {})]


@pytest.fixture()
def pbf(tmp_path):
    tag = lambda t: "".join(f'<tag k="{k}" v="{v}"/>' for k, v in t.items())   # noqa: E731
    text = '<?xml version="1.0"?><osm version="0.6">' + "".join(f'<node id="{i}" lat="{a}" lon="{o}" version="1">{tag(t)}</node>' for i, a, o, t in NODES)
    refs = "".join(f'<nd ref="{n}"/>' for n in (10, 11, 12, 13, 10))
    text += f'<way id="7" version="1">{refs}{tag({"amenity": "bus_station", "name": "Coaches"})}</way>'
    text += f'<relation id="8" version="1"><member type="node" ref="4" role="stop"/><member type="node" ref="3" role=""/>{tag({"type": "route", "route": "bus"})}</relation></osm>'
    src, out = tmp_path / "t.osm", tmp_path / "t.osm.pbf"
    src.write_text(text)
    with osmium.SimpleWriter(str(out)) as w:
        for o in osmium.FileProcessor(str(src)):
            w.add(o)
    return str(out)


def test_stations_by_mode_and_area(pbf):
    s = load_stations([pbf, pbf]).set_index("osm_id")
    assert s["mode"].to_dict() == {1: "rail", 2: "metro", 3: "tram", 4: "bus", 5: "bus", 7: "bus"}
    assert s.loc[1, "name"] == "Central" and s.loc[1, "operator"] == "R" and s.loc[7, "kind"] == "bus_station"
    assert (s.loc[7, "lat"], s.loc[7, "lon"]) == pytest.approx((0.02, 0.01))     # the centre of the outline, the repeated first node not counted twice
    aoi = gpd.GeoDataFrame(geometry=[shapely.box(-1, -1, 1, 1)], crs=4326)
    assert set(load_stations(pbf, aoi, modes=("bus",))["osm_id"]) == {4, 7}


def test_bus_lines(pbf):
    stops, calls = load_bus_lines(pbf)
    assert set(stops["id"]) == {4, 5} and calls.to_records(index=False).tolist() == [(8, 4)]     # a member that is no bus stop is not a call


def test_station_mode_of_an_interchange():
    assert station_mode({"railway": "station", "subway": "yes", "train": "yes"}) == "rail"
    assert station_mode({"public_transport": "station", "light_rail": "yes"}) == "light_rail"
    assert station_mode({"railway": "abandoned"}) is None
