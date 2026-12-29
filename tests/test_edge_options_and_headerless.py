"""``how``/``min_trips`` of the edge methods, and reading a CSV without a header."""

from __future__ import annotations

import pytest
from polars.testing import assert_frame_equal

from pyGTFSHandler.feed import Feed
from pyGTFSHandler.utils.io.csv_reading import validate_and_load_csv

from .test_determinism import DAY, WINDOW, feed_dir  # noqa: F401 - fixture


def test_edge_headway_mean_is_the_default_all(feed_dir):  # noqa: F811
    feed = Feed(feed_dir)
    default = feed.get_headway_at_edges(DAY, *WINDOW)
    for how in ("all", "mean"):
        assert_frame_equal(default, feed.get_headway_at_edges(DAY, *WINDOW, how=how))


@pytest.mark.parametrize("method, how", [("get_headway_at_edges", "max"), ("get_speed_at_edges", "add"), ("get_speed_at_edges", "best")])
def test_edge_methods_refuse_unknown_how(feed_dir, method, how):  # noqa: F811
    with pytest.raises(ValueError, match="how must be"):
        getattr(Feed(feed_dir), method)(DAY, *WINDOW, how=how)


def test_edge_speed_min_trips(feed_dir):  # noqa: F811
    feed = Feed(feed_dir)
    every = feed.get_speed_at_edges(DAY, *WINDOW)
    few = int(every["n_trips"].min())
    assert every.height > feed.get_speed_at_edges(DAY, *WINDOW, min_trips=few).height


def test_csv_without_header(tmp_path):
    path = tmp_path / "stops.txt"
    path.write_text("S1,A,40.0,-3.7\nS2,B,40.1,-3.7\n", encoding="utf-8")
    parsed, _ = validate_and_load_csv(str(path), header=False)
    assert parsed.height == 2
