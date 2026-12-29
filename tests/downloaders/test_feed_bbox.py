import os
import zipfile

from shapely.geometry import box

from pyGTFSHandler.downloaders.utils.feed_bbox import feed_touches_area, feeds_in_bbox, read_feed_bbox, stops_bbox, write_feed_bbox


def _folder(root, name, pts):
    d = root / name
    d.mkdir()
    (d / "stops.txt").write_text("stop_id,stop_lat,stop_lon\n" + "".join(f"{i},{la},{lo}\n" for i, (lo, la) in enumerate(pts)))
    return str(d)


def test_bbox_ignores_invalid_stops(tmp_path):
    d = tmp_path / "f"
    d.mkdir()
    (d / "stops.txt").write_text("stop_id,stop_lat,stop_lon\na,40.1,-70.2\nb,41,-71\nc,0,0\nd,x,y\n")
    m = stops_bbox(str(d))
    assert m["bbox"] == [-71.0, 40.1, -70.2, 41.0] and m["n_stops"] == 2


def test_zip_sidecar_and_search(tmp_path):
    z = tmp_path / "f.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("stops.txt", "stop_id,stop_lat,stop_lon\na,35,-100\nb,36,-99\n")
    write_feed_bbox(str(z))
    assert os.path.isfile(str(z) + ".bbox.json") and read_feed_bbox(str(z))["n_stops"] == 2
    ne = _folder(tmp_path, "ne", [(-71, 41), (-70.5, 41.5)])
    write_feed_bbox(ne)
    assert feeds_in_bbox(str(tmp_path), [-72, 40, -70, 42]) == [ne]
    assert feeds_in_bbox(str(tmp_path), [-101, 34, -98, 37]) == [str(z)]


def test_wide_feed_needs_a_stop_in_the_area(tmp_path):
    wide = _folder(tmp_path, "wide", [(-120, 35), (-71.2, 41.1)])
    assert feed_touches_area(wide, box(-72, 40, -70, 42))
    assert not feed_touches_area(wide, box(-110, 36, -105, 37)) and not feed_touches_area(wide, box(-100, 36, -90, 37), exact=True)
    assert feed_touches_area(wide, box(-100, 36, -90, 37), exact=False)
