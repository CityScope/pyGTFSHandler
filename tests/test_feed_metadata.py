"""What the files say of agencies and routes."""
import pytest

from pyGTFSHandler.utils.feed_metadata import own_contacts, route_extents, route_facts, source_kinds

from .gtfs_builder import write_gtfs


def _agencies(*rows):
    return [{"agency_id": str(i), "agency_timezone": "UTC", "agency_name": n, "agency_url": u, "agency_phone": p} for i, (n, u, p) in enumerate(rows)]


def test_contacts_of_one_agency_only(tmp_path):
    feed = write_gtfs(tmp_path / "f", {"agency.txt": _agencies(("A", "https://www.a.com/bus", "+34 900 11 22 33"), ("B", "http://region.org", "012"), ("C", "http://region.org", ""), ("D", "http://region.org", ""))})
    assert own_contacts(feed) == {"A": {"a.com", "900112233"}, "B": frozenset(), "C": frozenset(), "D": frozenset()}
    assert source_kinds(feed) == {"B": "public", "C": "public", "D": "public"}


@pytest.mark.parametrize(("name", "url", "kind"), [
    ("Consorcio Regional de Transportes", "http://x.es", "public"), ("City of Boston", "http://x.com", "public"), ("Red Coach S.A.", "http://red.com", "private"),
    ("Red Coach", "https://transit.county.gov/x", "public"), ("Verkehrsverbund Nord", "http://x.de", "public"), ("Republic Coaches", "http://x.com", None), ("Blue Lines, LLC", "http://x.com", "private"), ("Autocares Verdes S. L.", "http://x.com", "private")])
def test_source_kinds(tmp_path, name, url, kind):
    assert list(source_kinds(write_gtfs(tmp_path / "f", {"agency.txt": _agencies((name, url, ""))})).values()) == ([kind] if kind else [])


def test_a_public_publisher_makes_its_agencies_public(tmp_path):
    files = {"agency.txt": _agencies(("Red", "http://red.com", "")), "feed_info.txt": [{"feed_publisher_name": "Junta de la Region", "feed_publisher_url": "http://x.es", "feed_lang": "es"}]}
    assert source_kinds(write_gtfs(tmp_path / "f", files)) == {"Red": "public"}


def test_full_length_of_a_route(tmp_path):
    files = {"stops.txt": [{"stop_id": s, "stop_lat": 40 + i, "stop_lon": -3} for i, s in enumerate("abc")], "trips.txt": [{"trip_id": "t", "route_id": "r", "service_id": "s"}, {"trip_id": "u", "route_id": "q", "service_id": "s"}],
             "stop_times.txt": [{"trip_id": t, "stop_id": s, "stop_sequence": i} for t, line in (("t", "abc"), ("u", "ab")) for i, s in enumerate(line)]}
    found = route_extents(write_gtfs(tmp_path / "f", files))
    assert round(found["r"]) == 222 and round(found["q"]) == 111


def test_type_speed_and_stops_of_a_route(tmp_path):
    clock = {"a": "23:30:00", "b": "24:30:00", "c": "25:30:00"}
    files = {"stops.txt": [{"stop_id": s, "stop_lat": 40 + i, "stop_lon": -3} for i, s in enumerate("abc")], "trips.txt": [{"trip_id": "t", "route_id": "r", "service_id": "s"}],
             "routes.txt": [{"route_id": "r", "route_type": 101}, {"route_id": "unused", "route_type": 3}],
             "stop_times.txt": [{"trip_id": "t", "stop_id": s, "stop_sequence": i, "arrival_time": clock[s], "departure_time": clock[s]} for i, s in enumerate("abc")]}
    facts = route_facts(write_gtfs(tmp_path / "f", files))
    assert facts["route_id"].to_list() == ["r"] and facts["route_type"].to_list() == [101]
    assert round(facts["kmh"][0]) == 111 and sorted(facts["lat"][0]) == [40, 41, 42]
