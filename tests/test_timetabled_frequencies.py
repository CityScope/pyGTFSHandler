"""Feeds that list every vehicle with its own times and describe the same trips in `frequencies.txt` (Madrid's city buses)."""
from __future__ import annotations

from datetime import datetime

import pytest

from pyGTFSHandler import Feed
from pyGTFSHandler.utils.timetabled_frequencies import folder_is_timetable

STOPS = "stop_id,stop_name,stop_lat,stop_lon\nA,A,40.40,-3.70\nB,B,40.41,-3.70\nC,C,40.42,-3.70\n"


def _write(folder, starts, freq):
    folder.mkdir()
    t = lambda m: f"{m // 60:02d}:{m % 60:02d}:00"  # noqa: E731
    (folder / "agency.txt").write_text("agency_id,agency_name,agency_url,agency_timezone\n1,X,http://x.org,Europe/Madrid\n")
    (folder / "stops.txt").write_text(STOPS)
    (folder / "routes.txt").write_text("route_id,agency_id,route_short_name,route_long_name,route_type\nR,1,R,R,3\n")
    (folder / "calendar.txt").write_text("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nW,1,1,1,1,1,0,0,20260101,20261231\n")
    (folder / "trips.txt").write_text("route_id,service_id,trip_id,direction_id\n" + "".join(f"R,W,T{i},0\n" for i in range(len(starts))))
    (folder / "stop_times.txt").write_text("trip_id,arrival_time,departure_time,stop_id,stop_sequence\n" + "".join(
        f"T{i},{t(m + 5 * k)},{t(m + 5 * k)},{s},{k + 1}\n" for i, m in enumerate(starts) for k, s in enumerate("ABC")))
    (folder / "frequencies.txt").write_text("trip_id,start_time,end_time,headway_secs\n" + "".join(f"T{i},{a},{b},{h}\n" for i, a, b, h in freq))
    return folder


@pytest.fixture
def timetable(tmp_path):
    return _write(tmp_path / "a", [425, 440, 455, 470], [(i, "7:00:00", "7:59:59", 900) for i in range(4)])


@pytest.fixture
def template(tmp_path):
    return _write(tmp_path / "b", [420], [(0, "7:00:00", "8:00:00", 900)])


def _departures(folder):
    day = datetime(2026, 5, 6)
    f = Feed([str(folder)], start_date=day, end_date=day)
    d = f._frequencies_to_departures_lean(f.filter(date=day, frequencies=True)).collect()
    return sorted(d.filter(d["stop_id"].str.starts_with("A"))["departure_time"].to_list())


def test_timetable_is_not_repeated(timetable):
    assert folder_is_timetable(timetable)
    with pytest.warns(UserWarning, match="are a timetable"):
        got = _departures(timetable)
    assert got == [m * 60 for m in (425, 440, 455, 470)]


def test_template_is_expanded(template):
    assert not folder_is_timetable(template)
    assert _departures(template) == [m * 60 for m in (420, 435, 450, 465)]


def test_folder_without_frequencies(tmp_path):
    assert not folder_is_timetable(tmp_path)
