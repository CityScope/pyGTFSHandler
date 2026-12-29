"""Lines missing in the newer version of a feed."""
from pyGTFSHandler.utils.lost_lines import line_places, lost_lines, older_version_problem, write_lines

from .gtfs_builder import write_gtfs


def _feed(path, lines, empty=()):
    """``lines``: {route id: (name, latitude of the first of three stops)}; ``empty``: routes listed without trips."""
    stops = [{"stop_id": f"{r}{i}", "stop_lat": lat + i / 100, "stop_lon": -3} for r, (_, lat) in lines.items() for i in range(3)]
    run = [r for r in lines if r not in empty]
    return write_gtfs(path, {
        "routes.txt": [{"route_id": r, "route_short_name": n, "route_type": 3} for r, (n, _) in lines.items()], "stops.txt": stops,
        "trips.txt": [{"trip_id": "t" + r, "route_id": r, "service_id": "s"} for r in run],
        "stop_times.txt": [{"trip_id": "t" + r, "stop_id": f"{r}{i}", "stop_sequence": i, "departure_time": "08:00:00", "arrival_time": "08:00:00"} for r in run for i in range(3)]})


def test_lost_lines_and_their_feed(tmp_path):
    old = _feed(tmp_path / "old", {"a": ("L1", 40), "b": ("L2", 41), "c": ("L3", 42), "d": ("L4", 43)})
    new = _feed(tmp_path / "new", {"x": ("l1", 40), "b": ("L2", 41), "c": ("L3", 50)}, empty=("b",))
    assert lost_lines(new, old) == ["b", "c", "d"]     # without trips, the same name in another town, gone
    (old / "frequencies.txt").touch()
    out = write_lines(old, ["b", "c", "d"], tmp_path / "out")
    assert line_places(out)["name"].to_list() == ["l2", "l3", "l4"] and not (out / "frequencies.txt").exists()
    assert lost_lines(old, old) == []


def test_an_older_version_of_another_operator_is_refused(tmp_path):
    now = _feed(tmp_path / "now", {"a": ("L1", 40), "b": ("L2", 41)})
    assert older_version_problem(now, _feed(tmp_path / "more", {"a": ("L1", 40), "b": ("L2", 41), "c": ("L3", 42)})) == ""
    assert "0%" in older_version_problem(now, _feed(tmp_path / "other", {"a": ("L1", 50), "b": ("L2", 51)}))
    broken = _feed(tmp_path / "broken", {"a": ("L1", 40)})
    lines = (broken / "stop_times.txt").read_text().splitlines()
    (broken / "stop_times.txt").write_text("\n".join(lines[:2]))
    assert "one stop" in older_version_problem(now, broken)
