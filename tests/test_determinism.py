"""The same feed gives the same tables, row for row, on every run.

The feed has what can make results vary: several routes with identical times (ties), two frequency windows
per trip and a missing time that has to be interpolated.
"""

from __future__ import annotations

import json
from datetime import date, time

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from pyGTFSHandler.feed import Feed
from pyGTFSHandler.maps.route_map import route_map
from pyGTFSHandler.models.stops import _merge_stop_clusters

from .gtfs_builder import minimal_agency, write_gtfs

DAY = date(2024, 6, 12)
WINDOW = (time(7), time(10))
N_STOPS = 8


@pytest.fixture
def feed_dir(tmp_path):
    routes = [f"R{r}" for r in range(6)]
    stops = [{"stop_id": f"S{i}", "stop_name": f"Stop {i}", "stop_lat": 40 + i / 200, "stop_lon": -3.7} for i in range(N_STOPS)]
    trips, stop_times, frequencies = [], [], []
    for route in routes:
        for k in range(4):
            trip = f"{route}_T{k}"
            order = range(N_STOPS) if k % 2 == 0 else range(N_STOPS - 1, -1, -1)
            trips.append({"route_id": route, "service_id": "SVC", "trip_id": trip, "direction_id": k % 2})
            for seq, i in enumerate(order, 1):
                # One intermediate time is left empty, to be interpolated.
                clock = "" if seq == 3 else f"08:{seq * 2:02d}:00"
                stop_times.append({"trip_id": trip, "arrival_time": clock, "departure_time": clock, "stop_id": f"S{i}", "stop_sequence": seq})
            if k >= 2:
                for start, end, headway in (("07:00:00", "08:00:00", 600), ("08:00:00", "10:00:00", 900)):
                    frequencies.append({"trip_id": trip, "start_time": start, "end_time": end, "headway_secs": headway})
    days = dict.fromkeys(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"], 1)
    return write_gtfs(
        tmp_path / "feed",
        {
            "agency.txt": minimal_agency(),
            "calendar.txt": [{"service_id": "SVC", **days, "start_date": "20240101", "end_date": "20241231"}],
            "routes.txt": [{"route_id": r, "route_short_name": r, "route_type": 3} for r in routes],
            "stops.txt": stops,
            "trips.txt": trips,
            "stop_times.txt": stop_times,
            "frequencies.txt": frequencies,
        },
    )


def _results(feed: Feed) -> dict[str, pl.DataFrame]:
    out = {"lf": feed.lf.collect()}
    for by in ("route_id", "shape_direction"):
        for how in ("best", "add", "all"):
            out[f"stop headway {by} {how}"] = feed.get_headway_at_stops(DAY, *WINDOW, by=by, how=how)
        for how in ("mean", "max", "min"):
            out[f"stop speed {by} {how}"] = feed.get_speed_at_stops(DAY, *WINDOW, by=by, how=how)
    for how in ("best", "add", "all"):
        out[f"edge headway {how}"] = feed.get_headway_at_edges(DAY, *WINDOW, how=how)
    for how in ("mean", "max", "min"):
        out[f"edge speed {how}"] = feed.get_speed_at_edges(DAY, *WINDOW, how=how)
    return out


def test_two_runs_give_identical_results(feed_dir):
    first, second = _results(Feed(feed_dir)), _results(Feed(feed_dir))
    for name, table in first.items():
        print(name)  # shown by pytest when a table differs
        assert_frame_equal(table, second[name], check_exact=False, rel_tol=1e-9, abs_tol=1e-9)


def test_shared_shapes_do_not_repeat_stop_times(feed_dir):
    lf = Feed(feed_dir).lf.collect()
    assert lf.height == lf.unique(["trip_id", "stop_sequence", "start_time"]).height
    assert (lf.filter(pl.col("stop_sequence") > 0)["shape_time_delta"] > 0).all()


def test_maps_embed_identical_data(feed_dir):
    def data(feed):
        html = route_map(feed, DAY).get_root().render()
        start = html.find('{"stops":')
        return json.JSONDecoder().raw_decode(html[start:])[0]

    assert data(Feed(feed_dir)) == data(Feed(feed_dir))


def test_merged_station_name_does_not_depend_on_row_order():
    rows = pl.DataFrame(
        {"stop_id": ["A", "B", "C", "D"], "cluster": [0, 0, 1, 1], "parent_station": ["P2", "P1", None, None]}
    )
    first = _merge_stop_clusters(rows.lazy()).sort("stop_id")
    assert_frame_equal(first, _merge_stop_clusters(rows.reverse().lazy()).sort("stop_id"))
    assert first["parent_station"].to_list() == ["P2", "P2", "C", "C"]
