"""One line published by two feeds, loaded together."""
from datetime import date

import polars as pl
import pytest

from pyGTFSHandler.feed import Feed

from .gtfs_builder import minimal_agency, write_gtfs

DAY = date(2024, 11, 6)


def _feed(path, prefix, hours, per_hour, route_type=3, frequency=False, line="ABCDEF", agency="City Bus", name="1"):
    """Stops A-B-C-D and back, ``per_hour`` trips each way; the stop ids and the exact times are the feed's own."""
    stops = [{"stop_id": f"{prefix}{s}", "stop_name": s, "stop_lat": 40.0 + 0.01 * i + (1e-4 if prefix == "y" else 0), "stop_lon": -3.0} for i, s in enumerate("ABCDEFGHIJ")]
    trips, times, freq = [], [], []
    clock = lambda m: f"{m // 60:02d}:{m % 60:02d}:00"   # noqa: E731
    for way, seq in enumerate((line, line[::-1])):
        starts = [hours[0] * 60] if frequency else [h * 60 + k * 60 // per_hour + 5 * (prefix == "y") for h in range(*hours) for k in range(per_hour)]
        for n, m in enumerate(starts):
            t = f"{prefix}{way}{n}"
            trips.append({"route_id": prefix + "r", "service_id": prefix + "s", "trip_id": t})
            times += [{"trip_id": t, "arrival_time": clock(m + 3 * i), "departure_time": clock(m + 3 * i), "stop_id": prefix + s, "stop_sequence": i} for i, s in enumerate(seq)]
            if frequency:
                freq.append({"trip_id": t, "start_time": clock(hours[0] * 60), "end_time": clock(hours[1] * 60), "headway_secs": 3600 // per_hour})
    files = {"agency.txt": [minimal_agency()[0] | {"agency_name": agency}], "stops.txt": stops, "trips.txt": trips, "stop_times.txt": times,
             "routes.txt": [{"route_id": prefix + "r", "agency_id": "AG1", "route_short_name": name, "route_type": route_type}],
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
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4, line=line, agency="Red Coach", name="Boston - New York"),
                              _feed(tmp_path / "y", "y", (7, 21), 1, line=line, agency="Blue Coach", name="Boston - New York")])
    assert left == {"x", "y"} and feed.feed_conflicts.is_empty() and not feed.agency_pairs["one"].any()


def test_authority_and_operator_with_the_same_line_number_are_one_service(tmp_path):
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4, agency="Transport Authority", name="191"), _feed(tmp_path / "y", "y", (7, 21), 1, agency="Coach Company S.A.", name="L-191 Center")])
    assert left == {"x"} and feed.agency_pairs["one"].all()


def test_a_whole_long_route_is_one_service_without_names_or_times(tmp_path):
    feed, left = _feeds_left([_feed(tmp_path / "x", "x", (6, 22), 4, line="ABCDEFGHIJ", agency="Authority", name="191"),
                              _feed(tmp_path / "y", "y", (7, 21), 1, line="ABCDEFGHIJ", agency="Company", name="Center - North")])
    assert left == {"x"} and feed.agency_pairs["routes"].min() == 1 and feed.agency_pairs["times"].max() < 0.1


def test_copy_under_another_name_is_found_by_its_times(tmp_path):
    pair = [_feed(tmp_path / "x", "x", (6, 22), 4, agency="Authority", name="191"), _feed(tmp_path / "z", "z", (7, 21), 1, agency="Company", name="North")]
    assert _feeds_left(pair)[1] == {"x"}


def test_one_company_with_two_kinds_of_trains_keeps_both(tmp_path):
    pair = [_feed(tmp_path / "x", "x", (6, 22), 4, agency="Rail", name="C1"), _feed(tmp_path / "y", "y", (7, 21), 1, agency="Rail", name="Regional")]
    assert _feeds_left(pair)[1] == {"x", "y"}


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
