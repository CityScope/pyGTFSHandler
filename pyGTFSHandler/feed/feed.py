"""Feed: one or more GTFS feeds as lazy tables."""
from __future__ import annotations

from ..representative_date import select_representative_date
from pathlib import Path
from datetime import datetime, time, date
from typing import Optional, Union, List
import geopandas as gpd
import polars as pl
from ..analysis.filtering import FeedFilteringMixin
from ..analysis.stops import FeedAnalysisMixin
from ..analysis.edges import FeedEdgeAnalysisMixin

from .loading import (
    _FeedLoadingMixin,
)



"""TODO: revise filter_by_time_range with frequencies
TODO: revise headway func to work with all possible by, at and hows especially 'shape_direction' 'all' instead of 'max'
"""


class Feed(_FeedLoadingMixin, FeedFilteringMixin, FeedAnalysisMixin, FeedEdgeAnalysisMixin):
    """
    Represents and orchestrates a complete GTFS feed.

    This class integrates various GTFS components (calendar, trips, stops, etc.)
    into a single, queryable data structure. It handles the loading, filtering,
    and joining of all relevant GTFS files.

    Attributes:
        gtfs_dir (List[Path]): List of Path objects for the directories containing GTFS data.
        calendar (Calendar): An object handling `calendar.txt` and `calendar_dates.txt`.
        routes (Routes): An object handling `routes.txt`.
        trips (Trips): An object handling `trips.txt`, filtered by calendar and routes.
        stops (Stops): An object handling `stops.txt`, optionally filtered by an Area of Interest.
        stop_times (StopTimes): An object handling `stop_times.txt`, linking trips and stops.
        trip_shape_ids_lf (pl.LazyFrame): A LazyFrame mapping generated shape IDs to trip IDs.
        shapes (Shapes): An object handling `shapes.txt` data.
        lf (pl.LazyFrame): The main, integrated LazyFrame containing denormalized schedule data.
    """

    def __init__(
        self,
        gtfs_dirs: Union[List[Union[str, Path]], str, Path],
        aoi: Optional[Union[gpd.GeoDataFrame, gpd.GeoSeries]] = None,
        stop_group_distance: float = 0,
        start_date: Optional[datetime | date] = None,
        end_date: Optional[datetime | date] = None,
        date_type: Optional[list[str] | str] = None,
        start_time: Optional[datetime | time] = None,
        end_time: Optional[datetime | time] = None,
        route_types: Optional[list[int] | list[str] | int | str] = None,
        service_ids: Optional[List[str]] = None,
        trip_ids: Optional[List[str]] = None,
        stop_ids: Optional[List[str]] = None,
        route_ids: Optional[List[str]] = None,
        check_files:bool=True,
        min_file_id: int = 0,
        load_shapes: bool = True,
        same_stop_distance: float = 3.0,
        dedupe_trips: bool = True,
    ) -> None:
        """Loads, filters and integrates one or more GTFS directories into a `Feed`.

        This is the main entry point of the library: pass one or more
        uncompressed GTFS directories (or zip files) and get back a `Feed`
        whose `self.lf` is a single denormalized LazyFrame joining stops,
        stop_times, trips, routes, calendar and shapes. Internally this
        just calls `self.load(...)` (component loading/filtering), then
        `self.load_shapes(...)` and `self.build_lf(...)` -- see those
        methods' docstrings for the detailed pipeline.

        Args:
            gtfs_dirs: One or more paths to GTFS directories or `.zip` files.
            aoi: Optional Area of Interest (GeoDataFrame/GeoSeries) used to
                geospatially filter stops.
            stop_group_distance: If greater than 0, cluster stops within
                this distance of each other under a shared `parent_station`.
            start_date: Inclusive lower bound on service dates to load.
            end_date: Inclusive upper bound on service dates to load.
            date_type: Optional weekday/weekend/holiday classification
                filter (see `Calendar.filter_by_date_type`).
            start_time: Lower bound of the daily time window to load.
            end_time: Upper bound of the daily time window to load.
            route_types: Optional route type filter (names, codes, or a
                mix); `None`/`"all"` keeps every route type.
            service_ids: Optional explicit `service_id` allow-list.
            trip_ids: Optional explicit `trip_id` allow-list.
            stop_ids: Optional explicit `stop_id` allow-list.
            route_ids: Optional explicit `route_id` allow-list.
            check_files: If `True` (default), validate each GTFS file's
                schema/mandatory columns via `utils.gtfs_checker` while loading.
            min_file_id: Starting index used to tag rows with which source
                `gtfs_dirs` entry they came from (`file_id` column); relevant
                mainly when merging feeds with `concat_feeds`.
            dedupe_trips: If `True` (default), trips that publish the same
                service twice are removed once a SERVICE DAY is selected: at
                load when `start_date == end_date`, otherwise when
                `dedupe_trips_for_day(day)` is called (the scoring does).
                Only trips running that day are compared, so service ids need
                no checking (see `utils.trip_dedupe`): same parent-station
                sequence, a scheduled trip inside a frequency window deleted,
                overlapping frequency windows joined into one, repeated
                scheduled trips collapsed.
            same_stop_distance: Stops closer than this many meters (3 by
                default; transitive) are the SAME stop: they all get one
                `stop_id` (the smallest of the group) in `stops`,
                `stop_times` and `parent_station`. This merges the copies of
                one stop that several feeds of the same operator carry
                (`<id>_file_0`, `<id>_file_4`, ...) and the platform records
                of one pole. `0` disables it.
            load_shapes: If `True` (default), read real `shapes.txt`
                geometry where available; if `False`, always use
                straight-line stop-to-stop shapes (faster, see
                `load_shapes`'s docstring).

        Raises:
            ValueError: If any of `gtfs_dirs` is not a valid directory/zip.
            Exception: If the combination of filters leaves no stops,
                routes, services, trips, or stop_times.
        """
        self.calendar, self.routes, self.gtfs_dir, self.stop_times, self.stops, self.trips = self.load(
            gtfs_dirs=gtfs_dirs,
            aoi=aoi,
            stop_group_distance=stop_group_distance,
            start_date=start_date,
            end_date=end_date,
            date_type=date_type,
            start_time=start_time,
            end_time=end_time,
            route_types=route_types,
            service_ids=service_ids,
            trip_ids=trip_ids,
            stop_ids=stop_ids,
            route_ids=route_ids,
            check_files=check_files,
            min_file_id=min_file_id
        )

        if same_stop_distance and same_stop_distance > 0:
            self.stops.merge_close_stops(same_stop_distance, self.stop_times)

        self.trip_dedupe_report = {}
        self._dedupe_on_day_selection = dedupe_trips
        if dedupe_trips and start_date is not None and end_date is not None and \
                (start_date.date() if isinstance(start_date, datetime) else start_date) == (end_date.date() if isinstance(end_date, datetime) else end_date):
            self._dedupe_trips_for_day(start_date, rebuild=False)   # one service day selected at load

        self.shapes, self.trip_shape_ids_lf = self.load_shapes(
            self.stops, self.stop_times, self.trips, self.gtfs_dir, use_real_shapes=load_shapes,
            collision_registry=self.collision_registry, aoi=aoi,
        )

        self.lf = self.build_lf(
            self.calendar,
            self.routes,
            self.shapes,
            self.stop_times,
            self.stops,
            self.trips,
            self.trip_shape_ids_lf
        )

    def dedupe_trips_for_day(self, day: datetime | date) -> dict:
        """Removes the trips that publish the same service twice among the trips running on `day` (see `utils.trip_dedupe`).

        Meant to be called once a service day has been selected (the scoring functions do): every trip considered runs that day, so
        service ids are not compared. Idempotent; returns the report (counts of removed trips / joined frequency windows).

        Args:
            day: The service day.

        Returns:
            The report (counts of removed trips and joined frequency windows).
        """
        self._dedupe_trips_for_day(day, rebuild=True)
        return self.trip_dedupe_report

    def _dedupe_trips_for_day(self, day, rebuild: bool) -> None:
        from ..utils.trip_dedupe import dedupe_trips as _dedupe

        if isinstance(day, datetime):
            day = day.date()
        if getattr(self, "_deduped_day", None) == day:
            return
        services = self.calendar.get_services_in_date(day)
        if not services:
            return
        on_day = self.trips.lf.filter(pl.col("service_id").is_in(list(services)))
        ids = on_day.select("trip_id").collect()["trip_id"].to_list()
        keep_other = self.trips.lf.filter(~pl.col("trip_id").is_in(ids))
        t, s, f, rep = _dedupe(
            on_day, self.stop_times.lf.filter(pl.col("trip_id").is_in(ids)), self.stops.lf,
            None if self.stop_times.frequencies is None else self.stop_times.frequencies.filter(pl.col("trip_id").is_in(ids)),
            self.calendar.lf, self.calendar.exceptions_lf, single_day=True, routes=self.routes.lf,
        )
        gone = set(ids) - set(t.select("trip_id").collect()["trip_id"].to_list())
        other_f = None if self.stop_times.frequencies is None else self.stop_times.frequencies.filter(~pl.col("trip_id").is_in(ids))
        self.trips.lf = pl.concat([keep_other, t])
        self.stop_times.lf = pl.concat([self.stop_times.lf.filter(~pl.col("trip_id").is_in(ids)), s])
        if f is not None:
            self.stop_times.frequencies = pl.concat([other_f, f]) if other_f is not None else f
        self.trip_dedupe_report = rep
        self._deduped_day = day
        if rebuild and gone:
            self.lf = self.build_lf(self.calendar, self.routes, self.shapes, self.stop_times, self.stops, self.trips, self.trip_shape_ids_lf)

    def get_representative_date(
        self,
        start_date: Optional[datetime | date] = None,
        end_date: Optional[datetime | date] = None,
        date_type: Optional[str] = "weekday",
        route_types: Optional[list[int] | list[str] | int | str] = None,
        max_candidates: int = 60,
    ) -> Optional[date]:
        """Picks a single real, "typical" date to run a "typical day"
        analysis on, when the caller has no specific date in mind.

        Thin wrapper around `representative_date.select_representative_date`
        -- see that function's docstring for the full algorithm. In short:
        scores each candidate date by the MEDIAN, across `parent_station`s,
        of the count of DISTINCT departure times serving that station that
        day; groups dates into ISO weeks; scores each week by the MEDIAN of
        its `date_type`-valid days' scores; picks the best-scoring week;
        returns the day within it closest to that week's median score.

        This replaced an older, weaker proxy that just counted active
        `service_id`s per candidate date (`Calendar.get_services_in_date`),
        which had no notion of whether a date's service was actually
        full/typical and could be dominated by many small/seasonal
        calendars while a metro area's dominant, highest-stop-density
        agency had zero calendar coverage that day at all -- the root
        cause of a real bug where most of Boston's and San Francisco's
        transit stops silently vanished from `stops.parquet` (see
        `transitlos.stops.download_and_prepare_stops`'s module docstring).

        Args:
            start_date: Lower bound for candidate dates; defaults to
                `self.calendar.min_date`.
            end_date: Upper bound for candidate dates; defaults to
                `self.calendar.max_date`.
            date_type: `"weekday"` (default) restricts which days of each
                week count toward that week's score to Monday-Friday;
                pass `None` to allow every day of the week, or any other
                `Calendar.VALID_DATE_TYPES` value (e.g. a single weekday
                name, `"weekend"`, `"holiday"`).
            route_types: Optional route type filter -- if given, only
                trips of these route types are counted toward each
                station's distinct-departure-time score.
            max_candidates: Caps how many candidate ISO WEEKS are actually
                evaluated (repurposed from the old per-day meaning, since
                scoring is now vectorized over the whole window at once
                rather than one `.collect()` per candidate date) -- weeks
                are evenly subsampled across the window, so a multi-year
                calendar range doesn't turn this into an unbounded scan.

        Returns:
            The representative `datetime.date`, or `None` if the feed has
            no calendar date range at all (e.g. no `calendar.txt`/
            `calendar_dates.txt` rows survived loading). If the window has
            some calendar coverage but zero real service, a best-effort
            date is still returned rather than raising.
        """
        lo = start_date.date() if isinstance(start_date, datetime) else start_date
        hi = end_date.date() if isinstance(end_date, datetime) else end_date
        lo = lo or self.calendar.min_date
        hi = hi or self.calendar.max_date
        if lo is None or hi is None or lo > hi:
            return None

        try:  # centroid of all stops, used to look up public holidays
            lon, lat = self.stops.lf.select(pl.col("stop_lon").mean(), pl.col("stop_lat").mean()).collect().row(0)
        except Exception:
            lon = lat = None

        return select_representative_date(
            lon=lon,
            lat=lat,
            calendar=self.calendar,
            trips_lf=self.trips.lf,
            stop_times_lf=self.stop_times.lf,
            stops_lf=self.stops.lf,
            start_date=lo,
            end_date=hi,
            date_type=date_type,
            routes_lf=self.routes.lf if self.routes is not None else None,
            route_types=route_types,
            max_candidate_weeks=max_candidates,
        )
