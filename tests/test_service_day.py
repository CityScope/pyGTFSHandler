import pandas as pd

from pyGTFSHandler.service_day import own_day

COLS = "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
SEASON = ("2026-09-08", "2026-12-18", set())     # no public holidays


def _feed(path, calendar, trips):
    path.mkdir()
    (path / "calendar.txt").write_text(COLS + "".join(f"{s},{w},{a},{b}\n" for s, w, a, b in calendar), encoding="utf-8")
    (path / "trips.txt").write_text("trip_id,service_id\n" + "".join(f"{s}{i},{s}\n" for s, n in trips.items() for i in range(n)), encoding="utf-8")
    return path


def test_a_placeholder_service_does_not_hide_an_old_timetable(tmp_path):
    f = _feed(tmp_path / "f", [("wd", "1,1,1,1,1,0,0", "20230101", "20241231"), ("no", "0,0,0,0,0,0,0", "99990101", "99991231")], {"wd": 9, "no": 2})
    assert own_day(f, "2026-10-28", *SEASON) in pd.date_range("2024-10-28", "2024-10-31")


def test_a_feed_whose_main_calendar_has_ended(tmp_path):
    f = _feed(tmp_path / "f", [("wd", "1,1,1,1,1,0,0", "20230101", "20251231"), ("rest", "0,0,1,0,0,0,0", "20230101", "20271231")], {"wd": 90, "rest": 3})
    assert own_day(f, "2026-10-28", *SEASON) < pd.Timestamp("2026-01-01")


def test_a_smaller_timetable_that_runs_now_is_used(tmp_path):
    f = _feed(tmp_path / "f", [("old", "1,1,1,1,1,0,0", "20230101", "20251231"), ("new", "1,1,1,1,1,0,0", "20260101", "20271231")], {"old": 90, "new": 60})
    assert own_day(f, "2026-10-28", *SEASON) == pd.Timestamp("2026-10-28")


def _lines(path, calendar, trips, departures=None):
    """A feed with a line per service prefix (``A1``, ``A2``: line A) and, if given, the first departure hour of every service."""
    _feed(path, calendar, trips)
    rows = [(f"{s}{i}", s, s[0], i) for s, n in trips.items() for i in range(n)]
    (path / "trips.txt").write_text("trip_id,service_id,route_id\n" + "".join(f"{t},{s},{r}\n" for t, s, r, _ in rows), encoding="utf-8")
    (path / "routes.txt").write_text("route_id,route_short_name\n" + "".join(f"{r},{r}\n" for r in sorted({x[2] for x in rows})), encoding="utf-8")
    (path / "stop_times.txt").write_text("trip_id,departure_time,stop_id,stop_sequence\n" + "".join(f"{t},{6 + i // 6:02d}:{i % 6}0:00,a,1\n{t},23:00:00,b,2\n" for t, _, _, i in rows), encoding="utf-8")
    return path


WD = "1,1,1,1,1,0,0"


def test_an_old_timetable_is_measured_in_the_season_and_not_at_christmas(tmp_path):
    f = _feed(tmp_path / "f", [("wd", WD, "20230101", "20241231")], {"wd": 9})
    d = own_day(f, "2026-10-28", *SEASON)
    assert d.year == 2024 and d.month in (10, 11)


def test_the_ended_lines_of_a_large_feed_count(tmp_path):
    f = _lines(tmp_path / "f", [("A1", WD, "20260101", "20271231"), ("B1", WD, "20260101", "20261015"), ("C1", WD, "20260101", "20261015")], {"A1": 90, "B1": 2, "C1": 2})
    assert own_day(f, "2026-10-28", *SEASON) == pd.Timestamp("2026-10-15")


def test_overlapping_versions_of_a_timetable_are_avoided(tmp_path):
    f = _lines(tmp_path / "f", [("A1", WD, "20260101", "20261110"), ("A2", WD, "20261013", "20271231")], {"A1": 60, "A2": 60})
    assert own_day(f, "2026-10-28", *SEASON) in (pd.Timestamp("2026-10-08"), pd.Timestamp("2026-11-11"))


def test_a_single_day_with_extra_services_does_not_set_the_usual_service(tmp_path):
    f = _lines(tmp_path / "f", [("A1", WD, "20260101", "20271231"), ("A2", WD, "20261117", "20261117")], {"A1": 30, "A2": 90})
    assert own_day(f, "2026-10-28", *SEASON) == pd.Timestamp("2026-10-28")


def test_a_summer_timetable_and_a_feed_without_working_days(tmp_path):
    f = _feed(tmp_path / "f", [("s", WD, "20260615", "20260831")], {"s": 9})
    assert own_day(f, "2026-10-28", *SEASON).month == 6
    assert own_day(_feed(tmp_path / "g", [("s", "0,0,0,0,0,1,1", "20260101", "20261231")], {"s": 9}), "2026-10-28", *SEASON) is None
    assert own_day(_feed(tmp_path / "h", [("s", "0,0,0,0,1,0,0", "20260101", "20261231")], {"s": 9}), "2026-10-28", *SEASON) == pd.Timestamp("2026-10-30")


def test_a_public_holiday_is_not_used(tmp_path):
    f = _feed(tmp_path / "f", [("wd", WD, "20260101", "20271231")], {"wd": 9})
    assert own_day(f, "2026-10-28", "2026-09-08", "2026-12-18", {pd.Timestamp("2026-10-28")}) in (pd.Timestamp("2026-10-27"), pd.Timestamp("2026-10-29"))
    one = _feed(tmp_path / "g", [("wd", WD, "20261028", "20261028")], {"wd": 9})
    assert own_day(one, "2026-10-28", "2026-09-08", "2026-12-18", {pd.Timestamp("2026-10-28")}) == pd.Timestamp("2026-10-28")
