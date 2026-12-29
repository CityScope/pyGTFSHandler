"""One line published by two feeds, loaded together."""
from datetime import date

import polars as pl
import pytest

from pyGTFSHandler.feed import Feed

from .gtfs_builder import minimal_agency, write_gtfs

DAY = date(2024, 11, 6)


def _feed(path, prefix, hours, per_hour, route_type=3, frequency=False, line="ABCDEF", agency="City Bus", name="1", step=0.01, late=None, pace=3, agency_id="AG1", route=None, **contact):
    """Stops A-B-C-D and back, ``per_hour`` trips each way; the stop ids and the exact times are the feed's own."""
    stops = [{"stop_id": f"{prefix}{s}", "stop_name": s, "stop_lat": 40.0 + step * i + (1e-4 if prefix == "y" else 0), "stop_lon": -3.0} for i, s in enumerate("ABCDEFGHIJ")]
    trips, times, freq = [], [], []
    clock = lambda m: f"{m // 60:02d}:{m % 60:02d}:00"   # noqa: E731
    for way, seq in enumerate((line, line[::-1])):
        starts = [hours[0] * 60] if frequency else [h * 60 + k * 60 // per_hour + (5 * (prefix == "y") if late is None else late) for h in range(*hours) for k in range(per_hour)]
        for n, m in enumerate(starts):
            t = f"{prefix}{way}{n}"
            trips.append({"route_id": route or prefix + "r", "service_id": prefix + "s", "trip_id": t})
            times += [{"trip_id": t, "arrival_time": clock(m + pace * i), "departure_time": clock(m + pace * i), "stop_id": prefix + s, "stop_sequence": i} for i, s in enumerate(seq)]
            if frequency:
                freq.append({"trip_id": t, "start_time": clock(hours[0] * 60), "end_time": clock(hours[1] * 60), "headway_secs": 3600 // per_hour})
    files = {"agency.txt": [minimal_agency()[0] | {"agency_id": agency_id, "agency_name": agency, "agency_url": f"https://{agency.replace(' ', '')}.com".lower()} | contact], "stops.txt": stops, "trips.txt": trips, "stop_times.txt": times,
             "routes.txt": [{"route_id": route or prefix + "r", "agency_id": agency_id, "route_short_name": name, "route_type": route_type}],
             "calendar.txt": [{"service_id": prefix + "s", "monday": 1, "tuesday": 1, "wednesday": 1, "thursday": 1, "friday": 1, "saturday": 0, "sunday": 0, "start_date": "20240101", "end_date": "20241231"}]}
    return write_gtfs(path, files | ({"frequencies.txt": freq} if freq else {}))


def _feeds_left(dirs, **options):
    feed = Feed(dirs, start_date=DAY, end_date=DAY, stop_group_distance=100, **options)
    return feed, set(feed.lf.select(pl.col("trip_id").str.slice(0, 1)).unique().collect()["trip_id"])


@pytest.mark.parametrize("frequency", [False, True])
def test_the_feed_with_more_service_stays(tmp_path, frequency):
    dirs = [_feed(tmp_path / "x", "x", (6, 22), 4, frequency=frequency), _feed(tmp_path / "y", "y", (7, 21), 2)]
    feed, left = _feeds_left(dirs)
    assert left == {"x"} and feed.feed_conflicts.height == 2 and feed.feed_conflicts["stop_pattern_id"].n_unique() == 1
    assert _feeds_left(dirs, resolve_feed_conflicts=False)[1] == {"x", "y"}


def test_day_and_evening_lines_stay(tmp_path):
    assert _feeds_left([_feed(tmp_path / "x", "x", (6, 18), 4), _feed(tmp_path / "y", "y", (20, 23), 2)])[1] == {"x", "y"}


def _runs(feed, prefix):
    return feed.lf.filter(pl.col("trip_id").str.starts_with(prefix)).select("trip_id").unique().collect().height


def test_long_line_that_contains_a_frequent_short_one_stays_and_no_stop_loses_service(tmp_path):
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4), _feed(tmp_path / "y", "y", (7, 21), 1, line="ABCDEFGH")])
    assert left == {"x", "y"} and feed.feed_conflicts.height == 2
    assert _runs(feed, "y") == 2 * 14 and _runs(feed, "x") == 2 * (64 - 14)


def test_short_line_goes_when_the_long_one_is_as_frequent(tmp_path):
    assert _feeds_left([_feed(tmp_path / "x", "x", (7, 21), 1), _feed(tmp_path / "y", "y", (6, 22), 2, line="ABCDEFGH")])[1] == {"y"}


@pytest.mark.parametrize("line", ["ABC", "ABCDEF"])
def test_two_companies_with_the_same_stops_stay(tmp_path, line):
    """High-speed trains or intercity buses of two companies: same stations, other names, other times."""
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4, line=line, agency="Red Coach", agency_id="RED", name="Boston - New York", step=0.5),
                              _feed(tmp_path / "y", "y", (7, 21), 1, line=line, agency="Blue Coach", agency_id="BLUE", name="Boston - New York", step=0.5)])
    assert left == {"x", "y"} and feed.feed_conflicts.is_empty() and not feed.agency_pairs["one"].any()


def test_authority_and_operator_with_the_same_line_number_are_one_service(tmp_path):
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4, agency="Transport Authority", name="191"), _feed(tmp_path / "y", "y", (7, 21), 1, agency="Coach Company S.A.", name="L-191 Center")])
    assert left == {"x"} and feed.agency_pairs["one"].all()


def test_two_companies_on_a_whole_long_route_stay_unless_known(tmp_path):
    pair = [_feed(tmp_path / "x", "x", (6, 22), 4, line="ABCDEFGHIJ", agency="Red", agency_id="RED", name="North", step=0.2), _feed(tmp_path / "y", "y", (7, 21), 1, line="ABCDEFGHIJ", agency="Blue", agency_id="BLUE", name="Center", step=0.2)]
    assert _feeds_left(pair)[1] == {"x", "y"}
    assert _feeds_left(pair, known_agencies={("RED", "Blue S.L."): True})[1] == {"x"}


def test_same_departures_are_one_service_though_later_times_differ(tmp_path):
    x, z = _feed(tmp_path / "x", "x", (6, 22), 4, agency="Authority", name="A"), _feed(tmp_path / "z", "z", (6, 22), 4, agency="Company", name="B")
    rows = (z / "stop_times.txt").read_text().splitlines()
    late = [",".join(v if i not in (1, 2) else f"{v[:3]}{int(v[3:5]) + int(r.split(',')[4]) * 2:02d}:30" for i, v in enumerate(r.split(","))) for r in rows[1:] if int(r.split(",")[1][3:5]) + int(r.split(",")[4]) * 2 < 60]
    (z / "stop_times.txt").write_text("\n".join([rows[0], *late]) + "\n")
    feed, _ = _feeds_left([x, z])
    assert feed.agency_pairs["one"].all() and feed.agency_pairs["met"].min() >= 0.5


def test_copy_under_another_name_is_found_by_its_times(tmp_path):
    pair = [_feed(tmp_path / "x", "x", (6, 22), 4, agency="Authority", name="191"), _feed(tmp_path / "z", "z", (7, 21), 1, agency="Company", name="North")]
    assert _feeds_left(pair)[1] == {"x"}


def _pair(tmp_path, x=None, y=None, **both):
    """Two agencies on one route at other minutes."""
    return [_feed(tmp_path / "x", "x", (6, 22), 4, **{"agency": "Red S.A.", "name": "North", "agency_id": "RED"} | both | (x or {})),
            _feed(tmp_path / "y", "y", (7, 21), 1, **{"agency": "Blue Ltd", "name": "Center", "agency_id": "BLUE"} | both | (y or {}))]


LOCAL, REGIONAL, NATIONAL = 0.01, 0.15, 0.5   # degrees between stops: 6, 83 and 278 km


@pytest.mark.parametrize(("step", "x", "y", "compete"), [
    (LOCAL, {}, {"pace": 5}, False),                                                        # never on a local route
    (REGIONAL, {}, {"pace": 5}, True), (REGIONAL, {}, {}, False),                           # equal travel times
    (REGIONAL, {"agency": "Transport Authority"}, {"pace": 5}, False),
    (REGIONAL, {}, {"pace": 5, "late": 0}, False),                                          # departures that meet
    (REGIONAL, {}, {"pace": 5, "agency_id": "RED"}, False), (REGIONAL, {}, {"pace": 5, "agency": "Red Lines Ltd"}, False),
    (REGIONAL, {}, {"pace": 5, "agency_id": ""}, False), (REGIONAL, {}, {"pace": 5, "agency": "Blue"}, False),   # no id, or not known to be private
    (NATIONAL, {}, {"agency_id": "", "agency": "Blue"}, True), (NATIONAL, {}, {"late": 0}, False),
    (NATIONAL, {"route": "1"}, {"route": "1"}, False), (NATIONAL, {"route": "1"}, {"route": "1", "pace": 5}, True),
    (NATIONAL, {"route": "line-1"}, {"route": "line-1", "pace": 5}, False),
    (NATIONAL, {}, {}, True), (NATIONAL, {"agency": "Transport Authority"}, {}, True),
    (NATIONAL, {"agency": "Transport Authority"}, {"agency": "City Council"}, False),
    (NATIONAL, {"agency_phone": "+34 900 123 456"}, {"agency_phone": "900123456"}, False)])
def test_competitors_have_to_be_clear(tmp_path, step, x, y, compete):
    feed, left = _feeds_left(_pair(tmp_path, x, y, step=step))
    assert left == ({"x", "y"} if compete else {"x"}) and (feed.agency_pairs["competing"].list.len() > 0).all() == compete
    if y.get("late") == 0:   # the same departures are removed whoever runs them
        return
    names = [(x.get("agency", "Red S.A."), y.get("agency", "Blue Ltd"))]
    assert _feeds_left(_pair(tmp_path / "known", x, y, step=step), known_agencies={names[0]: False})[1] == {"x", "y"}


def test_a_line_inside_another_is_no_duplicate_without_proof(tmp_path):
    assert _feeds_left(_pair(tmp_path, {"line": "ABC"}))[1] == {"x", "y"}


def test_other_mode_is_no_conflict(tmp_path):
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4), _feed(tmp_path / "y", "y", (6, 22), 2, route_type=0)])
    assert left == {"x", "y"} and feed.feed_conflicts.is_empty()


def test_a_wider_load_is_resolved_when_the_day_is_chosen(tmp_path):
    feed = Feed([_feed(tmp_path / "x", "x", (6, 22), 4), _feed(tmp_path / "y", "y", (7, 21), 2)], stop_group_distance=100)
    assert feed.feed_conflicts is None
    feed.dedupe_trips_for_day(DAY)
    assert set(feed.lf.select(pl.col("trip_id").str.slice(0, 1)).unique().collect()["trip_id"]) == {"x"}


def test_directions_come_from_the_pattern(tmp_path):
    lf = Feed(_feed(tmp_path / "x", "x", (6, 8), 1)).lf.select("trip_id", "direction_id", "stop_pattern_id").unique().collect()
    ways = lf.with_columns(pl.col("trip_id").str.slice(1, 1).alias("way")).group_by("way").agg(pl.col("direction_id").unique())
    assert sorted(ways["direction_id"].explode().to_list()) == [0, 1] and lf["stop_pattern_id"].n_unique() == 1


@pytest.mark.parametrize(("allowed", "left"), [({"xr", "yr"}, {"x", "y"}), ({"xr"}, {"x"}), (set(), {"x"})])
def test_only_routes_the_law_allows_compete(tmp_path, allowed, left):
    """Both routes have to be allowed; what the user knows of two agencies goes first."""
    dirs = _pair(tmp_path, step=NATIONAL)
    assert _feeds_left(dirs, may_compete=lambda folder: allowed)[1] == left
    assert _feeds_left(dirs, may_compete=lambda folder: allowed, known_agencies={("Red S.A.", "Blue Ltd"): False})[1] == {"x", "y"}
