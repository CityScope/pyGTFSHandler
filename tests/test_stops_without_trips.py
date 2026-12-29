from pyGTFSHandler.utils.stops_without_trips import read_stops


def test_served_and_idle_stops(tmp_path):
    (tmp_path / "stops.txt").write_text("\ufeffstop_id,stop_lat,stop_lon,location_type\na,60.0,10.0,0\nb,60.1,10.0,\nst,60.1,10.0,1\nbad,,10.0,0\n", encoding="utf-8")
    (tmp_path / "stop_times.txt").write_text("trip_id,stop_id\nt,a \n", encoding="utf-8")
    t = read_stops(tmp_path)
    assert t["served"].tolist() == [True, False] and t["lat"].tolist() == [60.0, 60.1]


def test_a_broken_feed_has_no_say(tmp_path):
    assert read_stops(tmp_path).empty
