"""Stop patterns, directions and the same service in several feeds."""
import numpy as np
import polars as pl

from pyGTFSHandler.utils.feed_conflicts import feed_conflicts, repeated_trips, same_times
from pyGTFSHandler.utils.one_service import agency_key, line_numbers
from pyGTFSHandler.utils.run_matching import removed_runs
from pyGTFSHandler.utils.stop_patterns import near_stations, shared_stations, stop_patterns

H = 3600


def _calls(trips):
    return pl.DataFrame([(t, i, s, m, r) for t, m, r, seq in trips for i, s in enumerate(seq)],
                        schema=["trip_id", "stop_sequence", "station", "mode", "route_id"], orient="row")


def _patterns(trips):
    return {r["trip_id"]: (r["stop_pattern_id"], r["direction_id"]) for r in stop_patterns(_calls(trips)).iter_rows(named=True)}


def test_shared_and_skipped_stations():
    longs = [np.array([0, 1, 2, 3, 4]), np.array([1, 9, 2, 3]), np.array([3, 2, 1])]
    shared, skipped = shared_stations(np.array([1, 2, 3]), longs)
    assert shared.tolist() == [3, 3, 1] and skipped.tolist() == [0, 1, 0]


def test_short_line_joins_and_skipping_line_does_not():
    p = _patterns([("1", "bus", "r", "abcde"), ("2", "bus", "q", "bcd"), ("3", "bus", "r", "ace")])
    assert p["1"] == p["2"]
    assert p["3"][0] != p["1"][0]


def test_ninety_percent():
    line = "abcdefghijklmnopqrst"
    p = _patterns([("1", "bus", "r", line), ("one", "bus", "r", line.replace("j", "")), ("four", "bus", "r", "abdeghjklmnpqrst")])
    assert p["one"] == p["1"] and p["four"][0] != p["1"][0]


def test_modes_apart():
    p = _patterns([("1", "bus", "r", "abcd"), ("2", "rail", "q", "abcd")])
    assert p["1"][0] != p["2"][0]


def test_directions():
    p = _patterns([("1", "bus", "r", "abcdef"), ("2", "bus", "r", "abcdef"), ("back", "bus", "r", "fedcba"), ("other", "bus", "r", "fxdyba")])
    assert p["1"] == p["2"] and p["1"][1] == 0
    assert p["back"] == (p["1"][0], 1)


def test_opposite_way_on_other_streets_needs_one_route():
    same = _patterns([("1", "bus", "r", "abcdef"), ("2", "bus", "r", "fxdcya")])
    apart = _patterns([("1", "bus", "r", "abcdef"), ("2", "bus", "q", "fxdcya")])
    assert same["1"][0] == same["2"][0] and same["1"][1] != same["2"][1]
    assert apart["1"][0] != apart["2"][0]


def test_repeated_station_and_order_of_rows():
    trips = [("1", "bus", "r", "aabccd"), ("2", "bus", "r", "abcd"), ("3", "bus", "r", "dcba")]
    assert _patterns(trips) == _patterns(trips[::-1])
    assert _patterns(trips)["1"] == _patterns(trips)["2"]


def _service(rows):
    return pl.DataFrame(rows, schema=["stop_pattern_id", "direction_id", "file_id", "first", "last", "runs"], orient="row").with_columns(service=pl.lit(0, pl.Int64))


def _kept(rows):
    return set(feed_conflicts(_service(rows)).filter("kept")["file_id"])


def test_feed_with_more_service_stays():
    assert _kept([("p", 0, 0, 6 * H, 22 * H, 100), ("p", 0, 1, 7 * H, 21 * H, 40)]) == {0}


def test_day_and_night_complement():
    assert _kept([("p", 0, 0, 6 * H, 22 * H, 100), ("p", 0, 1, 23.5 * H, 29 * H, 10)]) == {0, 1}


def test_night_past_midnight_overlaps_the_early_service():
    assert _kept([("p", 0, 0, 5 * H, 22 * H, 100), ("p", 0, 1, 24 * H, 30 * H, 10)]) == {0}


def test_two_small_feeds_together_beat_one():
    assert _kept([("p", 0, 0, 6 * H, 13 * H, 40), ("p", 0, 1, 14 * H, 22 * H, 40), ("p", 0, 2, 7 * H, 21 * H, 60)]) == {0, 1}


def test_pattern_of_one_feed_is_no_conflict():
    assert feed_conflicts(_service([("p", 0, 0, 0, 1, 1), ("q", 0, 1, 0, 1, 1)])).is_empty()


def test_trunk_of_two_branches_follows_its_route():
    p = _patterns([("a", "bus", "r", "abcdefg"), ("b", "bus", "q", "abcdehij"), ("b2", "bus", "q", "abcdehij"), ("ra", "bus", "r", "abcde"), ("qb", "bus", "q", "abcde")])
    assert p["ra"] == p["a"] and p["qb"] == p["b"] and p["a"][0] != p["b"][0]


def test_stops_placed_apart_by_two_feeds():
    trips = [("1", "bus", "r", "abcdef"), ("2", "bus", "q", "abcdxf")]
    near = pl.DataFrame({"station": ["e", "x"], "other": ["x", "e"]})
    found = dict(stop_patterns(_calls(trips), near=near).select("trip_id", "stop_pattern_id").iter_rows())
    assert found["1"] == found["2"] and _patterns(trips)["1"] != _patterns(trips)["2"]


def test_near_stations_of_other_feeds_only():
    stops = pl.DataFrame({"stop_id": ["a", "b", "c", "d"], "parent_station": [None] * 4, "stop_lat": [40.0, 40.001, 40.0011, 41.0], "stop_lon": [0.0] * 4, "file_id": [0, 0, 1, 1]}, schema_overrides={"parent_station": pl.Utf8})
    assert set(near_stations(stops).iter_rows()) == {("a", "c"), ("c", "a"), ("b", "c"), ("c", "b")}


def test_same_run_in_two_feeds():
    run = lambda t, f, seq, start: [(t, f, "2", s, start + 300.0 * i) for i, s in enumerate(seq)]   # noqa: E731
    rows = run("long", 0, "abcdefg", 0) + run("part", 1, "bcdef", 330) + run("later", 1, "bcdef", 900) + run("own", 0, "bcdef", 330)
    calls = pl.DataFrame(rows, schema=["trip_id", "file_id", "mode", "station", "time"], orient="row")
    none = pl.DataFrame(schema={"station": pl.Utf8, "other": pl.Utf8})
    assert repeated_trips(same_times(calls, none, 0.9)) == ["part"]


def test_runs_are_paired_and_the_shorter_goes():
    clock = lambda stops, t: {s: t + 60 * i for i, s in enumerate(stops)}   # noqa: E731
    runs = {f"s{k}": clock("bcde", k * 600) for k in range(6)} | {f"l{k}": clock("abcdef", k * 1800) for k in range(2)}
    short, long = [t for t in runs if t[0] == "s"], [t for t in runs if t[0] == "l"]
    assert len(removed_runs(long, short, runs, {}, 0.9)) == 2 and set(removed_runs(long, short, runs, {}, 0.9)) <= set(short)
    assert set(removed_runs(short, long, runs, {}, 0.9)) == set(removed_runs(long, short, runs, {}, 0.9))


def test_line_numbers_and_agency_names():
    assert line_numbers("L-191 Center") == line_numbers("0191") == {"191"} and line_numbers("C1") == {"c1"} and not line_numbers("AVE")
    assert agency_key("Coach Company, S.A.") == agency_key("COACH COMPANY SL")
