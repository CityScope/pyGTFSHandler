"""Stop patterns of a ``Feed`` and removal of the service that several of its feeds publish."""
from __future__ import annotations

from datetime import date

import polars as pl

from ..utils import io
from ..utils.feed_conflicts import feed_conflicts, repeated_trips, same_times
from ..utils.one_service import PAIR, compare_agencies, service_groups
from ..utils.run_matching import removed_runs
from ..utils.stop_patterns import SAME, near_stations, stop_patterns


def _service_rows(trips: pl.LazyFrame, stop_times: pl.LazyFrame, frequencies: pl.LazyFrame | None) -> pl.DataFrame:
    """One row per trip or frequency window: pattern, direction, feed, first and last departure (s) and number of runs."""
    rows = trips.select("trip_id", "stop_pattern_id", "direction_id", "file_id").join(
        stop_times.sort("stop_sequence").group_by("trip_id").agg(pl.col("departure_time").drop_nulls().first().cast(pl.Float64).alias("first")), on="trip_id")
    rows = rows.with_columns(pl.col("first").alias("last"), pl.lit(1.0).alias("runs"))
    if frequencies is not None:
        windows = frequencies.select("trip_id", pl.col("start_time").cast(pl.Float64).alias("_a"), pl.col("end_time").cast(pl.Float64).alias("_b"), pl.col("headway_secs").cast(pl.Float64).alias("_h"))
        rows = rows.join(windows, on="trip_id", how="left").with_columns(
            pl.coalesce("_a", "first").alias("first"), pl.coalesce("_b", "last").alias("last"),
            pl.coalesce(((pl.col("_b") - pl.col("_a")) / pl.col("_h")).ceil().clip(lower_bound=1), "runs").alias("runs")).drop("_a", "_b", "_h")
    return rows.drop_nulls(["first", "last"]).collect()


class FeedPatternMixin:
    """Stop patterns of the trips and the conflicts between feeds on a service day."""

    _near_stations: pl.DataFrame | None = None   # set at load when there are several feeds
    agency_pairs: pl.DataFrame | None = None

    def _pattern_calls(self, *columns: str) -> pl.LazyFrame:
        """``trip_id``, ``stop_sequence``, ``station`` (parent station, or the stop) and the ``columns`` of every call."""
        parent = pl.col("parent_station").cast(pl.Utf8).replace("", None)
        stations = self.stops.lf.select("stop_id", pl.coalesce(parent, "stop_id").alias("station")).unique("stop_id")
        return self.stop_times.lf.select("trip_id", "stop_id", "stop_sequence", *columns).join(stations, on="stop_id")

    def _assign_stop_patterns(self) -> None:
        """Write ``stop_pattern_id`` and ``direction_id`` (0 or 1, the way along the pattern) in the trips."""
        calls = self._pattern_calls().join(self.trips.lf.select("trip_id", "route_id"), on="trip_id")
        if self.routes is None:
            calls = calls.with_columns(pl.lit("3").alias("mode"))
        else:
            mode = pl.col("route_type").cast(pl.Utf8).fill_null("3")
            calls = calls.join(self.routes.lf.select("route_id", mode.alias("mode")).unique("route_id"), on="route_id", how="left").with_columns(pl.col("mode").fill_null("3"))
        self._near_stations = near_stations(self.stops.lf.collect()) if len(self.gtfs_dir) > 1 else None
        found = stop_patterns(calls.collect(), near=self._near_stations).lazy()
        self.trips.lf = self.trips.lf.drop("direction_id", "stop_pattern_id", strict=False).join(found, on="trip_id", how="left")

    def _agencies(self) -> pl.DataFrame:
        """``route_id``, ``agency`` (name; id if unnamed) and ``line`` (short name, else long name) of every route."""
        names = []
        for i, folder in enumerate(self.gtfs_dir):
            path = io.search_file(folder, "agency.txt")
            table = None if path is None else io.read_csv_lazy(path)
            if table is None or "agency_name" not in table.collect_schema().names():
                continue
            table = table.with_columns(pl.lit(None, pl.Utf8).alias("agency_id")) if "agency_id" not in table.collect_schema().names() else table
            names += [(i, a or "", n) for a, n in table.select(pl.col("agency_id", "agency_name").cast(pl.Utf8).str.strip_chars()).collect().iter_rows()]
        agencies = pl.DataFrame(names, schema={"file_id": pl.Int64, "_agency": pl.Utf8, "name": pl.Utf8}, orient="row").unique(["file_id", "_agency"], keep="first", maintain_order=True)
        first = agencies.unique("file_id", keep="first", maintain_order=True).select("file_id", pl.col("name").alias("_first"))
        routes = self.routes.lf.collect()
        text = [pl.col(c).cast(pl.Utf8).str.strip_chars().fill_null("") if c in routes.columns else pl.lit("") for c in ("agency_id", "route_short_name", "route_long_name")]
        routes = routes.select("route_id", pl.col("file_id").cast(pl.Int64), text[0].str.replace(r"_file_\d+$", "").alias("_agency"), pl.when(text[1] != "").then(text[1]).otherwise(text[2]).alias("line"))
        routes = routes.join(agencies, on=["file_id", "_agency"], how="left").join(first, on="file_id", how="left")
        return routes.select("route_id", pl.coalesce("name", "_first", "_agency").alias("agency"), "line").unique("route_id")

    def _drop_feed_conflicts(self, day: date) -> set:
        """Remove, among the trips of ``day``, the service that another feed publishes better.

        Agencies that compete on a pattern are different services and both stay (``utils.one_service``). Of one service, a trip is removed
        only against another trip of the feeds that keep the pattern; the shorter of the two goes (``utils.run_matching``).

        The compared feeds are kept in ``self.feed_conflicts`` and the compared agencies in ``self.agency_pairs``.

        Args:
            day: The service day.

        Returns:
            The trip ids removed.
        """
        services = self.calendar.get_services_in_date(day)
        on_day = self.trips.lf.filter(pl.col("service_id").is_in(list(services)))
        rows = _service_rows(on_day, self.stop_times.lf, self.stop_times.frequencies)
        rows = rows.join(on_day.select("trip_id", "route_id").collect(), on="trip_id").join(self._agencies(), on="route_id", how="left").with_columns(pl.col("agency", "line").fill_null(""))
        calls = self._pattern_calls("departure_time").rename({"departure_time": "time"}).with_columns(pl.col("time").cast(pl.Float64)).collect().join(rows.select("trip_id").unique(), on="trip_id", how="semi")
        calls = calls.sort("trip_id", "stop_sequence")
        near = self._near_stations if self._near_stations is not None else pl.DataFrame(schema={"station": pl.Utf8, "other": pl.Utf8})
        single = rows.filter(pl.col("runs") == 1).select("trip_id", "file_id", pl.col("stop_pattern_id").str.split("_").list.first().alias("mode")).unique("trip_id")
        same = same_times(calls.join(single, on="trip_id"), near, SAME)
        trips = rows.unique("trip_id").join(calls.group_by("trip_id").agg(pl.col("station").n_unique().alias("n")), on="trip_id")
        self.agency_pairs = compare_agencies(trips, same, calls, near, SAME)
        rows = rows.join(service_groups(trips, self.agency_pairs), on=["stop_pattern_id", "file_id", "agency"], how="left")
        self.feed_conflicts = feed_conflicts(rows)
        gone = self._worse_runs(rows, calls, near)
        gone += repeated_trips(self._not_competing(same.filter(~pl.col("trip_id").is_in(gone) & ~pl.col("other").is_in(gone)), trips))
        key = ["stop_pattern_id", "service", "file_id"]
        removed = rows.filter(pl.col("trip_id").is_in(gone)).group_by(key).agg(pl.col("runs").sum().alias("n_removed"))
        self.feed_conflicts = self.feed_conflicts.join(removed, on=key, how="left").with_columns(pl.col("n_removed").fill_null(0.0)).sort(key)
        if gone:
            stay = ~pl.col("trip_id").is_in(gone)
            self.trips.lf = self.trips.lf.filter(stay)
            self.stop_times.lf = self.stop_times.lf.filter(stay)
            if self.stop_times.frequencies is not None:
                self.stop_times.frequencies = self.stop_times.frequencies.filter(stay)
        return set(gone)

    def _not_competing(self, same: pl.DataFrame, trips: pl.DataFrame) -> pl.DataFrame:
        """The pairs ``same`` without those of two agencies that compete."""
        who = trips.select("trip_id", "file_id", "agency")
        named = same.join(who, on="trip_id").join(who.rename({"trip_id": "other", "file_id": "other_file", "agency": "other_agency"}), on="other")
        return named.join(self.agency_pairs.filter(~pl.col("one")), on=PAIR, how="anti").select(same.columns)

    def _worse_runs(self, rows: pl.DataFrame, calls: pl.DataFrame, near: pl.DataFrame) -> list:
        """The trips to remove in the patterns of ``self.feed_conflicts``.

        Args:
            rows: Result of :func:`_service_rows`, with ``service``.
            calls: ``trip_id``, ``station``, ``time`` (s), in order.
            near: ``station``, ``other``: stations taken as the same one.

        Returns:
            The trip ids.
        """
        key = ["stop_pattern_id", "service"]
        part = rows.join(self.feed_conflicts.select(*key, "file_id", "kept"), on=[*key, "file_id"])
        listed = part.group_by(key).agg((pl.col("runs") != 1).any().alias("_windows"))
        part = part.join(listed, on=key)
        windows = part.filter("_windows").with_columns(pl.concat_str("stop_pattern_id", pl.col("service").cast(pl.Utf8), separator="|").alias("stop_pattern_id"))
        gone = self._served_by(*(windows.filter(k).select("trip_id", "stop_pattern_id").unique() for k in (~pl.col("kept"), pl.col("kept"))), calls, near)
        part = part.filter(~pl.col("_windows"))
        times = calls.join(part.select("trip_id"), on="trip_id", how="semi").unique(["trip_id", "station"], keep="first", maintain_order=True)
        runs = {t: dict(zip(s, m)) for t, s, m in times.group_by("trip_id", maintain_order=True).agg("station", "time").iter_rows()}
        others = dict(near.group_by("station").agg("other").iter_rows())
        for _, way in part.sort("trip_id").group_by(*key, "direction_id", maintain_order=True):
            lost, kept = (way.filter(k)["trip_id"].to_list() for k in (~pl.col("kept"), pl.col("kept")))
            if lost and kept:
                gone += removed_runs(lost, kept, runs, others, SAME)
        return gone

    @staticmethod
    def _served_by(trips: pl.DataFrame, others: pl.DataFrame, calls: pl.DataFrame, near: pl.DataFrame) -> list:
        """The ``trips`` with at least ``SAME`` of their stations served by ``others`` of their pattern (both ``trip_id``, ``stop_pattern_id``)."""
        if trips.is_empty():
            return []
        calls = calls.select("trip_id", "station").unique()
        served = calls.join(others, on="trip_id").select("stop_pattern_id", "station").unique()
        served = pl.concat([served, served.join(near, on="station").select("stop_pattern_id", pl.col("other").alias("station"))]).unique()
        part = calls.join(trips, on="trip_id").join(served.with_columns(pl.lit(True).alias("_served")), on=["stop_pattern_id", "station"], how="left")
        part = part.group_by("trip_id").agg(pl.col("_served").fill_null(False).mean())
        return part.filter(pl.col("_served") >= SAME - 1e-9)["trip_id"].to_list()
