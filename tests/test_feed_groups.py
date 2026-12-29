"""Feeds grouped by a common service day."""
import pandas as pd

from pyGTFSHandler.feed_groups import accepted_days, feed_groups, group_days

COLS = "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
NEAR, SEASON = "2026-10-28", ("2026-09-08", "2026-12-18")


def _feed(path, *services):
    """A feed with one line; ``services``: (id, first day, last day, trips)."""
    path.mkdir()
    (path / "calendar.txt").write_text(COLS + "".join(f"{s},1,1,1,1,1,0,0,{a},{b}\n" for s, a, b, _ in services))
    (path / "routes.txt").write_text("route_id,route_short_name\nr,1\n")
    (path / "trips.txt").write_text("trip_id,service_id,route_id\n" + "".join(f"{s}{i},{s},r\n" for s, *_, n in services for i in range(n)))
    return path


def test_days_with_ninety_percent_are_accepted(tmp_path):
    f = _feed(tmp_path / "f", ("a", "20260901", "20261031", 100), ("b", "20261101", "20261231", 95), ("c", "20270101", "20270331", 80))
    d = accepted_days(f, NEAR, *SEASON, set())
    assert pd.Timestamp("2026-10-28") in d.index and pd.Timestamp("2026-11-11") in d.index
    assert pd.Timestamp("2027-02-10") not in d.index


def test_feeds_share_a_day_and_the_rest_is_grouped_again(tmp_path, monkeypatch):
    monkeypatch.setattr("pyGTFSHandler.feed_groups.public_holidays", lambda *a: set())
    feeds = [_feed(tmp_path / "a", ("s", "20260901", "20261115", 10)), _feed(tmp_path / "b", ("s", "20261102", "20270601", 10)),
             _feed(tmp_path / "old1", ("s", "20230101", "20241231", 10)), _feed(tmp_path / "old2", ("s", "20240601", "20250301", 10)),
             _feed(tmp_path / "never", ("s", "20261003", "20261004", 10))]
    g = feed_groups(feeds, NEAR, *SEASON, workers=1).set_index("feed")
    assert g.loc["a", "group"] == g.loc["b", "group"] and pd.Timestamp("2026-11-02") <= g.loc["a", "day"] <= pd.Timestamp("2026-11-15")
    assert g.loc["old1", "group"] == g.loc["old2", "group"] != g.loc["a", "group"]
    assert pd.isna(g.loc["never", "group"]) and g.loc["never", "error"] == "no service"


def _days(service, days, own):
    out = pd.Series(service, days)
    out.attrs["own_day"] = pd.Timestamp(own)
    return out


def test_most_feeds_then_most_service_then_nearest():
    d = pd.to_datetime(["2026-10-20", "2026-10-27", "2026-11-03"])
    a, b, c = _days([0.95, 1.0, 1.0], d, "2026-10-28"), _days([1.0, 1.0, 1.0], d, "2026-10-28"), _days([1.0], d[:1], d[0])
    g = group_days({"a": a, "b": b, "c": c})
    assert g["group"].nunique() == 1 and g["day"].iloc[0] == d[0]
    assert group_days({"a": a, "b": b})["day"].iloc[0] == d[1]


def test_no_christmas_or_summer_day_for_a_usual_feed(tmp_path):
    d = accepted_days(_feed(tmp_path / "f", ("s", "20260101", "20261231", 10)), NEAR, *SEASON, set()).index
    assert not ((d.month * 100 + d.day >= 1220) | ((d.month == 7) | (d.month == 8))).any()


def test_an_empty_optional_file_does_not_drop_the_feed(tmp_path):
    f = _feed(tmp_path / "f", ("s", "20260101", "20261231", 10))
    (f / "frequencies.txt").touch()
    (f / "calendar_dates.txt").touch()
    assert len(accepted_days(f, NEAR, *SEASON, set()))
