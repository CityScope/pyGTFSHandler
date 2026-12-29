"""Feed: one or more GTFS feeds as lazy tables."""
from __future__ import annotations

from ..representative_date import select_representative_date
from collections.abc import Callable, Collection
from pathlib import Path
from datetime import datetime, time, date
from typing import Optional, Union, List
import geopandas as gpd
import polars as pl
from ..analysis.filtering import FeedFilteringMixin
from ..analysis.stops import FeedAnalysisMixin
from ..analysis.edges import FeedEdgeAnalysisMixin

from .loading import _FeedLoadingMixin
from .patterns import FeedPatternMixin


class Feed(_FeedLoadingMixin, FeedPatternMixin, FeedFilteringMixin, FeedAnalysisMixin, FeedEdgeAnalysisMixin):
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
        resolve_feed_conflicts: bool = True,
        known_agencies: Optional[dict[tuple[str, str], bool]] = None,
        may_compete: Optional[Callable[[str], Collection[str]]] = None,
    ) -> None:
        """Load, filter and join GTFS folders or zips into ``self.lf``.

        Args:
            gtfs_dirs: GTFS folder(s) or zip(s).
            aoi: Area used to filter stops.
            stop_group_distance: If > 0, group stops within this distance under one ``parent_station``.
            start_date: First service date.
            end_date: Last service date.
            date_type: Weekday / weekend / holiday filter.
            start_time: Daily window start.
            end_time: Daily window end.
            route_types: Route type filter; None or ``"all"`` keeps all.
            service_ids: Allowed ``service_id``s.
            trip_ids: Allowed ``trip_id``s.
            stop_ids: Allowed ``stop_id``s.
            route_ids: Allowed ``route_id``s.
            check_files: Validate and clean the files while reading.
            min_file_id: ``file_id`` of the first folder.
            dedupe_trips: Remove repeated trips of a service day (at load if one day, else in ``dedupe_trips_for_day``).
            resolve_feed_conflicts: On a service day, keep each stop pattern published by several feeds only in the feeds with most service
                (at the same moment as ``dedupe_trips``); the comparison is in ``feed_conflicts``.
            known_agencies: ``{(agency, agency): one service or not}`` where the user knows it; the other pairs are decided from timetables, metadata and route length
                (``utils.one_service``; result in ``agency_pairs``).
            may_compete: Function from a feed folder to the ids of its routes that may have competitors, for the law of a country (``utils.feed_metadata.route_facts``
                helps to write one). The other routes never compete, unless ``known_agencies`` says so. None: every route may.
            same_stop_distance: Stops closer than this many metres share one ``stop_id``; 0 disables.
            load_shapes: Use ``shapes.txt``; False uses straight lines between stops.

        Raises:
            ValueError: If a path is not a folder or zip.
            Exception: If the filters leave no stops, routes, services, trips or stop times.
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

        self._assign_stop_patterns()
        self.trip_dedupe_report = {}
        self.feed_conflicts = None
        self.day_trips = None      # feed, trip_id, kept: the trips of the service day, once repeated ones are removed
        self.known_agencies, self.may_compete = known_agencies, may_compete
        self._resolve_feed_conflicts = resolve_feed_conflicts and len(self.gtfs_dir) > 1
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

    def drop_trips(self, trip_ids: Collection[str]) -> None:
        """Leaves trips out of the feed.

        Args:
            trip_ids: Ids of the trips, as in ``trips``.
        """
        self._drop_trips(trip_ids)
        self.lf = self.build_lf(self.calendar, self.routes, self.shapes, self.stop_times, self.stops, self.trips, self.trip_shape_ids_lf)

    def _drop_trips(self, trip_ids: Collection[str]) -> None:
        stay = ~pl.col("trip_id").is_in(list(trip_ids))
        self.trips.lf = self.trips.lf.filter(stay)
        self.stop_times.lf = self.stop_times.lf.filter(stay)
        if self.stop_times.frequencies is not None:
            self.stop_times.frequencies = self.stop_times.frequencies.filter(stay)

    def _dedupe_trips_for_day(self, day, rebuild: bool) -> None:
        from ..utils.trip_dedupe import dedupe_trips as _dedupe

        if isinstance(day, datetime):
            day = day.date()
        if getattr(self, "_deduped_day", None) == day:
            return
        services = self.calendar.get_services_in_date(day)
        if not services:
            return
        ran = self.trips.lf.filter(pl.col("service_id").is_in(list(services))).select("trip_id", "file_id").collect()
        lost = self._drop_feed_conflicts(day) if self._resolve_feed_conflicts else set()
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
        folders = {i: Path(d).name for i, d in enumerate(self.gtfs_dir)}
        self.day_trips = ran.select(pl.col("file_id").cast(pl.Int64).replace_strict(folders, return_dtype=pl.Utf8).alias("feed"), pl.col("trip_id").cast(pl.Utf8).str.replace(r"_file_\d+$", ""),
                                    (~pl.col("trip_id").is_in(list(gone | lost))).alias("kept"))
        self._deduped_day = day
        if rebuild and (gone or lost):
            self.lf = self.build_lf(self.calendar, self.routes, self.shapes, self.stop_times, self.stops, self.trips, self.trip_shape_ids_lf)

    def get_representative_date(
        self,
        start_date: Optional[datetime | date] = None,
        end_date: Optional[datetime | date] = None,
        date_type: Optional[str] = "weekday",
        route_types: Optional[list[int] | list[str] | int | str] = None,
        max_candidates: int = 60,
    ) -> Optional[date]:
        """A typical service date: the best day of the best week (see ``select_representative_date``).

        Args:
            start_date: First candidate; default the calendar's first date.
            end_date: Last candidate; default the calendar's last date.
            date_type: Days that count in each week (``"weekday"``, None for all...).
            route_types: Count only these route types.
            max_candidates: Maximum ISO weeks scored.

        Returns:
            The date, or None without a valid date range.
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
