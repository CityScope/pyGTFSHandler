"""Operator / authority / levels of Spanish feeds, on tiny synthetic feeds and municipalities."""
import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from pyGTFSHandler.downloaders.spain import operators as op


@pytest.fixture(scope="module")
def munis():
    # Madrid (28079) and a neighbour (28005) side by side; Sevilla (41091); Barcelona (08019)
    return gpd.GeoDataFrame({"GEOID": ["28079", "28005", "41091", "08019"]},
                            geometry=[box(-3.8, 40.3, -3.6, 40.5), box(-3.6, 40.3, -3.3, 40.5), box(-6.1, 37.3, -5.8, 37.5), box(2.0, 41.3, 2.3, 41.5)], crs=4326)


def _feed(tmp_path, name, agencies, routes, stops, trips=None):
    d = tmp_path / name
    d.mkdir()
    pd.DataFrame(agencies, columns=["agency_id", "agency_name"]).to_csv(d / "agency.txt", index=False)
    pd.DataFrame(routes, columns=["route_id", "agency_id", "route_short_name", "route_type"]).to_csv(d / "routes.txt", index=False)
    pd.DataFrame([(f"s{i}", x, y) for i, (x, y) in enumerate(stops)], columns=["stop_id", "stop_lon", "stop_lat"]).to_csv(d / "stops.txt", index=False)
    pd.DataFrame([("r1", "t1")], columns=["route_id", "trip_id"]).to_csv(d / "trips.txt", index=False)
    pd.DataFrame([("t1", f"s{i}", i) for i in range(len(stops))], columns=["trip_id", "stop_id", "stop_sequence"]).to_csv(d / "stop_times.txt", index=False)
    return d


MADRID = ((-3.7, 40.4), (-3.69, 40.41), (-3.68, 40.42), (-3.71, 40.40))


def test_named_operators_and_levels(tmp_path, munis):
    d = _feed(tmp_path, "a", [("1", "EMT Madrid")], [("r1", "1", "27", "3")], MADRID)
    feed, r = op.describe_feed(d, "Autobús urbano de Madrid", "EMT Madrid", munis)
    assert (r.loc[0, "authority_level"], r.loc[0, "route_level"], r.loc[0, "operator"]) == ("local", "local", "EMT Madrid")
    assert feed["authority_levels"] == "local" and feed["route_levels"] == "local" and feed["operators"] == "EMT Madrid"
    d = _feed(tmp_path, "b", [("1", "Renfe Cercanías")], [("r1", "1", "C1", "2")], MADRID)
    assert op.describe_feed(d, "Cercanías Madrid", "RENFE", munis)[1].loc[0, "authority_level"] == "national"
    d = _feed(tmp_path, "c", [("1", "Metro de Madrid")], [("r1", "1", "1", "1")], MADRID)
    assert op.describe_feed(d, "Metro de Madrid", "CRTM", munis)[1].loc[0, "authority_level"] == "regional"
    d = _feed(tmp_path, "tmb", [("1", "TMB")], [("r1", "1", "H8", "3")], ((2.15, 41.38), (2.16, 41.39)))
    assert op.describe_feed(d, "TMB", "TMB", munis)[1].loc[0, "authority_level"] == "regional"


def test_route_level_from_the_stop_geometry(tmp_path, munis):
    two_mun = ((-3.7, 40.4), (-3.65, 40.4), (-3.5, 40.4), (-3.4, 40.4))        # 2 in Madrid, 2 in the neighbour: regional
    d = _feed(tmp_path, "m", [("1", "Zzz")], [("r1", "1", "1", "3")], two_mun)
    assert op.describe_feed(d, "Zzz", "Zzz", munis)[1].loc[0, "route_level"] == "regional"
    to_seville = ((-3.7, 40.4), (-3.69, 40.41), (-5.99, 37.39), (-5.98, 37.4))   # half the stops in another community
    d = _feed(tmp_path, "i", [("1", "Zzz")], [("r1", "1", "1", "3")], to_seville)
    assert op.describe_feed(d, "Zzz", "Zzz", munis)[1].loc[0, "route_level"] == "interregional"


def test_route_rule_takes_the_authority_level_from_the_route(tmp_path, munis):
    d = _feed(tmp_path, "alsa", [("1", "ALSA")], [("r1", "1", "A", "3")], ((-3.7, 40.4), (-3.69, 40.41), (-5.99, 37.39), (-5.98, 37.4)))
    _, r = op.describe_feed(d, "ALSA", "ALSA", munis)
    assert (r.loc[0, "route_level"], r.loc[0, "authority_level"]) == ("interregional", "national")
    d = _feed(tmp_path, "alsa2", [("1", "ALSA")], [("r1", "1", "A", "3")], MADRID)
    assert op.describe_feed(d, "ALSA", "ALSA", munis)[1].loc[0, "authority_level"] == "local"


def test_private_operator(tmp_path, munis):
    d = _feed(tmp_path, "f", [("1", "FlixBus")], [("r1", "1", "F", "3")], ((-3.7, 40.4), (2.15, 41.38)))
    assert op.describe_feed(d, "Flixbus", "Flixbus", munis)[1].loc[0, "authority_level"] == "private"


def test_unknown_feed_uses_keywords_then_feed_default_then_geography(tmp_path, munis):
    d = _feed(tmp_path, "k1", [("1", "Autobuses Pepe")], [("r1", "1", "1", "3")], MADRID)
    r = op.describe_feed(d, "Servicio", "Ayuntamiento de Villaverde", munis)[1]
    assert (r.loc[0, "authority_level"], r.loc[0, "basis"]) == ("local", "keyword") and "Villaverde" in r.loc[0, "authority"]
    d = _feed(tmp_path, "k2", [("1", "Zzz Bus")], [("r1", "1", "1", "3")], MADRID)
    r = op.describe_feed(d, "Zzz", "Zzz", munis, defaults={"authority": "Consorcio X", "authority_level": "regional"})[1]
    assert (r.loc[0, "authority"], r.loc[0, "basis"]) == ("Consorcio X", "feed")
    feed, r = op.describe_feed(d, "Zzz", "Zzz", munis)
    assert r.loc[0, "basis"] == "geography" and feed["region"] == "Madrid" and feed["needs_review"]


def test_feed_lists_are_unique(tmp_path, munis):
    d = _feed(tmp_path, "u", [("1", "EMT Madrid"), ("2", "Metro de Madrid")], [("r1", "1", "1", "3"), ("r2", "2", "2", "1")], MADRID)
    rt = pd.read_csv(d / "routes.txt", dtype=str); rt.loc[1, "route_id"] = "r2"; rt.to_csv(d / "routes.txt", index=False)
    feed, r = op.describe_feed(d, "Mixed", "CRTM", munis)
    assert feed["operators"] == "EMT Madrid; Metro de Madrid" and feed["authority_levels"] == "local; regional"


def test_one_trip_per_shape_is_used(tmp_path, munis):
    d = _feed(tmp_path, "sh", [("1", "Zzz")], [("r1", "1", "1", "3")], MADRID)
    pd.DataFrame([("r1", "t1", "A"), ("r1", "t2", "B")], columns=["route_id", "trip_id", "shape_id"]).to_csv(d / "trips.txt", index=False)
    # shape A runs through Madrid only; shape B (trip t2) goes to Sevilla: only the stops of t2 are in another community
    st = [("t1", "s0", 0), ("t1", "s1", 1), ("t2", "s2", 0), ("t2", "s3", 1)]
    pd.DataFrame(st, columns=["trip_id", "stop_id", "stop_sequence"]).to_csv(d / "stop_times.txt", index=False)
    pd.DataFrame([("s0", -3.7, 40.4), ("s1", -3.69, 40.41), ("s2", -5.99, 37.39), ("s3", -5.98, 37.4)], columns=["stop_id", "stop_lon", "stop_lat"]).to_csv(d / "stops.txt", index=False)
    assert op.describe_feed(d, "Zzz", "Zzz", munis)[1].loc[0, "route_level"] == "interregional"


def test_shapes_are_generated_from_stop_sequences_and_every_route_has_level_and_shape(tmp_path, munis):
    d = _feed(tmp_path, "g", [("1", "Zzz")], [("r1", "1", "1", "3"), ("r2", "1", "2", "3")], MADRID)   # r2 has no trips
    pd.DataFrame([("r1", "t1"), ("r1", "t2"), ("r1", "t3")], columns=["route_id", "trip_id"]).to_csv(d / "trips.txt", index=False)
    st = [("t1", "s0", 0), ("t1", "s1", 1), ("t2", "s0", 0), ("t2", "s1", 1), ("t3", "s1", 0), ("t3", "s0", 1)]
    pd.DataFrame(st, columns=["trip_id", "stop_id", "stop_sequence"]).to_csv(d / "stop_times.txt", index=False)
    _, r = op.describe_feed(d, "Zzz", "Zzz", munis)
    r1, r2 = r.set_index("route_id").loc["r1"], r.set_index("route_id").loc["r2"]
    assert r1["n_shapes"] == 2 and r1["shape_ids"].count("gen_") == 2          # t1 and t2 share a shape, t3 runs the other way
    assert r2["route_level"] == "" and r2["shape_ids"] != ""                       # left empty in the table...
    assert op.with_feed_route_level(r).set_index("route_id").loc["r2", "route_level"] == r1["route_level"]   # ...filled when used


def test_tables_with_columns_in_any_order(tmp_path, munis):
    d = _feed(tmp_path, "ord", [("1", "Zzz")], [("r1", "1", "1", "3")], MADRID)
    pd.DataFrame([("t1", "r1")], columns=["trip_id", "route_id"]).to_csv(d / "trips.txt", index=False)                 # trip_id before route_id
    pd.DataFrame([(i, f"s{i}", "t1") for i in range(4)], columns=["stop_sequence", "stop_id", "trip_id"]).to_csv(d / "stop_times.txt", index=False)
    assert op.describe_feed(d, "Zzz", "Zzz", munis)[1].loc[0, "route_level"] == "local"


def test_stops_outside_spain_count_as_another_community(tmp_path, munis):
    d = _feed(tmp_path, "fr", [("1", "Zzz")], [("r1", "1", "1", "3")], ((2.7, 42.6), (2.8, 42.7), (3.0, 42.9), (3.1, 43.0)))   # France, far from every test municipality
    feed, r = op.describe_feed(d, "Zzz", "Zzz", munis)
    assert r.empty and feed["n_routes"] == 0                                    # a line entirely abroad is not loaded
    assert len(op.describe_feed(d, "Zzz", "Zzz", munis, drop_foreign=False)[1]) == 1
    d = _feed(tmp_path, "cb", [("1", "Zzz")], [("r1", "1", "1", "3")], ((-3.7, 40.4), (-3.69, 40.41), (2.7, 42.6), (2.8, 42.7)))
    assert op.describe_feed(d, "Zzz", "Zzz", munis)[1].loc[0, "route_level"] == "interregional"
