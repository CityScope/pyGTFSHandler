"""Tests of the units of `headway_secs`."""
import pandas as pd
import polars as pl
import pytest

from pyGTFSHandler.service_day import _frequency_runs
from pyGTFSHandler.utils.headway_units import headway_seconds, pandas_headway_seconds


@pytest.mark.parametrize("given, seconds", [
    ([600, 900, 1020, 17], [600, 900, 1020, 1020]),            # one operator of the feed in minutes
    ([5, 10, 30, 90], [300, 600, 1800, 5400]),                 # the whole feed in minutes
    ([90, 100, 120], [90, 100, 120]),                          # a metro in seconds
    (["600", "0", "", "x"], [600, None, None, None]),          # no headway
])
def test_headways_in_seconds(given, seconds):
    out = pandas_headway_seconds(pd.Series(given))
    assert [None if pd.isna(v) else v for v in out] == seconds


def test_each_feed_has_its_own_unit():
    t = pl.DataFrame({"headway_secs": [10, 30, 25, 600], "gtfs_name": ["a", "a", "b", "b"]})
    assert t.select(headway_seconds(feed="gtfs_name")).to_series().to_list() == [600, 1800, 25, 600]


def test_a_row_without_headway_does_not_spoil_the_departures():
    f = pd.DataFrame({"trip_id": ["a", "b", "b"], "start_time": ["06:00:00"] * 3, "end_time": ["07:00:00"] * 3, "headway_secs": ["0", "600", "900"]})
    assert _frequency_runs(f).to_dict() == {"b": 10.0}
