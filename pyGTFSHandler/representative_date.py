# -*- coding: utf-8 -*-
"""Picks a single real, "typical" service date out of a GTFS feed's
calendar window.

This is the real algorithm behind `Feed.get_representative_date` (kept as a
thin public wrapper in `feed.py`). It replaces an older, weaker proxy that
just counted active `service_id`s per candidate date
(`Calendar.get_services_in_date`) -- a count with no notion of whether a
date's service is actually full/typical, and one that can be dominated by
many small/seasonal calendars while a metro area's dominant,
highest-stop-density agency has zero calendar coverage that day at all
(this is exactly what caused Boston/San Francisco stops to vanish -- see
`transitlos.transit.stops.download_and_prepare_stops`'s module docstring).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import numpy as np
import polars as pl
from datetime import date as date_cls

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    from .models.calendar import Calendar


def _shortlist_weeks(iso_weeks: list[tuple[int, int]], max_candidate_weeks: int, per_date_all: pl.DataFrame) -> pl.DataFrame:
    """Keep the weeks with the most services when there are too many."""
    n_weeks = len(set(iso_weeks))
    if n_weeks > max_candidate_weeks:
        coarse_scores = (
            per_date_all.lazy()
            .with_columns(pl.col("service_ids").list.len().alias("coarse_score"))
            .group_by(["iso_year", "iso_week"])
            .agg(pl.col("coarse_score").median().alias("week_coarse_score"))
            .sort(["week_coarse_score", "iso_year", "iso_week"], descending=[True, False, False])
            .head(max_candidate_weeks)
            .collect()
        )
        per_date = per_date_all.join(
            coarse_scores.select(["iso_year", "iso_week"]), on=["iso_year", "iso_week"], how="semi"
        )
    else:
        per_date = per_date_all
    return per_date


def _valid_dates(date_type: Optional[str], lon: Optional[float], lat: Optional[float], calendar: Calendar, per_date: pl.DataFrame) -> set[date] | None:
    """Dates matching ``date_type``, preferring those without calendar exceptions."""
    # Which days are "valid" for the requested date_type (weekday/weekend/
    # a single named weekday/etc). Only valid days feed into a week's
    # median (step 5); every day still gets a raw score (step 3).
    if date_type is not None:
        # Unless the caller asked for holidays/weekends explicitly, also drop public
        # holidays (looked up at lon/lat = centroid of all stops). Best-effort: if the
        # lookup fails, fall back to the plain date_type.
        types = [date_type] if isinstance(date_type, str) else list(date_type)
        wants_off_days = any(
            t in ("holiday", "weekend", "saturday", "sunday") or t.startswith("non_") for t in types
        )
        valid_dates = None
        if not wants_off_days and lon is not None and lat is not None:
            try:
                valid_dates = set(
                    calendar.filter_by_date_type(per_date, types + ["workday"], lon, lat)["date"].to_list()
                )
            except Exception as exc:
                import warnings
                warnings.warn(f"representative date: holiday lookup failed ({exc}); holidays not excluded")
        if valid_dates is None:
            valid_dates = set(calendar.filter_by_date_type(per_date, date_type, None, None)["date"].to_list())
    else:
        valid_dates = set(per_date["date"].to_list())

    # A typical day is EITHER a holiday OR a normal day, never a mix. A date on which `calendar_dates.txt` changes the regular
    # `calendar.txt` service (a feed's own holidays, e.g. 25 December running the Sunday service on top of the Monday-Saturday one, special
    # events, strikes) is not a typical day: excluded unless off-days were asked for. Feeds whose whole schedule is in calendar_dates.txt
    # (no calendar.txt rows) are left to the public-holiday lookup above; if every date has exceptions nothing is excluded.
    if date_type is not None and not wants_off_days and getattr(calendar, "exceptions_lf", None) is not None and getattr(calendar, "lf", None) is not None:
        try:
            has_regular = calendar.lf.select(pl.len()).collect().item() > 0
            if has_regular:
                exc_dates = set(calendar.exceptions_lf.select("date").unique().collect()["date"].to_list())
                # calendar_dates dates are kept as days since 1970-01-01 (Int32); dates / datetimes are accepted too
                exc_dates = {(date_cls(1970, 1, 1) + timedelta(days=int(d))) if isinstance(d, (int, np.integer)) else (d.date() if hasattr(d, "date") and not isinstance(d, date_cls) else d)
                             for d in exc_dates}
                regular = {d for d in valid_dates if (d.date() if hasattr(d, "date") and not isinstance(d, date_cls) else d) not in exc_dates}
                if regular:
                    valid_dates = regular
        except Exception as exc:  # noqa: BLE001
            import warnings
            warnings.warn(f"representative date: calendar_dates exception filter skipped ({exc})")

    if not valid_dates:
        # Nothing matches the date_type at all in this window -- fall back
        # to treating every day as valid rather than returning None, so a
        # caller-supplied date_type that happens to match nothing in a
        # short window still gets a best-effort date.
        valid_dates = set(per_date["date"].to_list())
    return valid_dates


def _station_visits(trips_lf: pl.LazyFrame, routes_lf: Optional[pl.LazyFrame], route_types: Optional[list], stop_times_lf: pl.LazyFrame, stops_lf: pl.LazyFrame) -> pl.DataFrame:
    """Unique (service, station, departure time) visits."""
    # --- 2. Real (service_id, parent_station, departure_time) visits -----
    trips = trips_lf.select(
        [pl.col("trip_id"), pl.col("service_id").cast(pl.Utf8), pl.col("route_id")]
    ).unique()
    if routes_lf is not None and route_types:
        route_types_norm = (
            [route_types] if isinstance(route_types, (int, str)) else list(route_types)
        )
        keep_routes = routes_lf.filter(pl.col("route_type").is_in(route_types_norm)).select("route_id")
        trips = trips.join(keep_routes, on="route_id", how="semi")

    stop_times = stop_times_lf.select(["trip_id", "stop_id", "departure_time"])
    stops = stops_lf.select(["stop_id", "parent_station"]).unique()

    visits = (
        stop_times.join(trips, on="trip_id", how="inner")
        .join(stops, on="stop_id", how="inner")
        .select(["service_id", "parent_station", "departure_time"])
        .unique()  # dedupe exact duplicate/erroneous same-time entries
    )

    # --- 3/4. Per-day median over parent stations of the distinct-departure-time count ---------
    # Memory: the naive join (every candidate date x every visit of its services, then unique) is days x visits rows -- 18 GB for a feed with 22k
    # trips over 121 days. A day's score only depends on WHICH services run that day, and most days share the same set (weekdays of one
    # calendar), so each distinct service set is scored once, on its own, from the deduplicated (service, station, departure) visits.
    visits_df = visits.collect()
    return visits_df


def _daily_scores(per_date: pl.DataFrame, visits_df: pl.DataFrame) -> pl.DataFrame:
    """Score each date by the median visits per station of its services."""
    by_set: dict[tuple, list] = {}
    for d, sids in zip(per_date["date"].to_list(), per_date["service_ids"].to_list()):
        key = tuple(sorted({str(s) for s in (sids or []) if s is not None}))
        by_set.setdefault(key, []).append(d)
    score_of_set: dict[tuple, float] = {}
    for key in by_set:
        if not key:
            continue
        sub = visits_df.filter(pl.col("service_id").is_in(list(key)))
        if sub.is_empty():
            continue
        per_station = sub.select(["parent_station", "departure_time"]).unique().group_by("parent_station").agg(pl.len().alias("n_visits"))
        score_of_set[key] = float(per_station["n_visits"].median())
    rows = [(d, score_of_set[key]) for key, ds in by_set.items() if key in score_of_set for d in ds]
    daily_scores = pl.DataFrame({"date": [r[0] for r in rows], "day_score": [r[1] for r in rows]}) if rows else pl.DataFrame({"date": [], "day_score": []})
    return daily_scores


def _best_day_of_best_week(daily_scores: pl.DataFrame, per_date: pl.DataFrame, valid_dates: set[date] | None) -> date:
    """Best-scoring valid day of the best-scoring week."""
    day_score_map = dict(zip(daily_scores["date"].to_list(), daily_scores["day_score"].to_list()))

    # --- 5/6. Bucket into ISO weeks, score = median of valid days --------
    all_dates = sorted(per_date["date"].to_list())
    weeks: dict[tuple[int, int], list[date]] = {}
    for d in all_dates:
        if d not in valid_dates:
            continue
        iso_year, iso_week, _ = d.isocalendar()
        weeks.setdefault((iso_year, iso_week), []).append(d)

    if not weeks:
        fallback = sorted(valid_dates) or all_dates
        return fallback[0]

    # Weeks were already limited to `max_candidate_weeks` before the join.
    week_keys = sorted(weeks.keys())

    best_week_key = None
    best_week_score = -1.0
    for wk in week_keys:
        day_scores = [day_score_map.get(d, 0.0) for d in weeks[wk]]
        week_median = float(np.median(day_scores)) if day_scores else 0.0
        if week_median > best_week_score:
            best_week_score = week_median
            best_week_key = wk

    if best_week_key is None:
        fallback = sorted(valid_dates)
        return fallback[0]

    # --- 7. Within winning week, pick the day with the most services -----
    # (per explicit user instruction: ties in the week-level median are
    # broken by taking, among that week's valid days, the single day with
    # the highest raw score -- not the day closest to the week's median.
    # Ties between equally-highest days are broken by earliest date.)
    winning_days = weeks[best_week_key]
    best_day = None
    best_score = None
    for d in sorted(winning_days):
        score = day_score_map.get(d, 0.0)
        if best_score is None or score > best_score:
            best_score = score
            best_day = d

    return best_day


def select_representative_date(
    calendar: Calendar,
    trips_lf: pl.LazyFrame,
    stop_times_lf: pl.LazyFrame,
    stops_lf: pl.LazyFrame,
    start_date: date,
    end_date: date,
    date_type: Optional[str] = "weekday",
    routes_lf: Optional[pl.LazyFrame] = None,
    route_types: Optional[list] = None,
    max_candidate_weeks: int = 60,
    lon: Optional[float] = None,
    lat: Optional[float] = None,
) -> Optional[date]:
    """Pick the most typical service date between two dates.

    A date's score is the median, over parent stations, of its distinct departure times. The ISO week
    whose valid days have the highest median score wins, and its best-scoring valid day is returned.

    Args:
        calendar: ``Calendar`` instance.
        trips_lf: ``trip_id``, ``service_id``, ``route_id``.
        stop_times_lf: ``trip_id``, ``stop_id``, ``departure_time``.
        stops_lf: ``stop_id``, ``parent_station``.
        start_date: First date.
        end_date: Last date.
        date_type: Days that count in a week; None for all.
        routes_lf: ``route_id``, ``route_type``; needed by ``route_types``.
        route_types: Count only these route types.
        max_candidate_weeks: With more ISO weeks in the range, only this many are scored: those with the highest
            median, over their dates, of the number of active ``service_id``s.
        lon: Longitude for holiday lookup.
        lat: Latitude for holiday lookup.

    Returns:
        The date, or None if the range is empty. A date is still returned without any service.
    """
    if start_date is None or end_date is None or start_date > end_date:
        return None

    # --- 0. Two-phase bound to `max_candidate_weeks` BEFORE the expensive
    # visits join happens. `Calendar.get_services_in_date_range` expands
    # every day in `[start_date, end_date]` to its active service_ids --
    # that alone is cheap (no trip-level data involved) even across a
    # multi-year range. What is NOT cheap is joining that against the real
    # per-station visit tuples: cost is proportional to (candidate days) x
    # (avg active service_ids/day) x (avg visits/service), which for a
    # multi-year unbounded range is large enough to OOM a memory-
    # constrained machine.
    #
    # So a cheap pass (active services per day, no join) over the whole range
    # picks the `max_candidate_weeks` weeks that are then scored accurately.
    # Evenly spaced weeks could all miss a feed whose validity is short within
    # the range.
    per_date_all = calendar.get_services_in_date_range(start_date, end_date, date_type=None)
    if per_date_all.is_empty():
        return None

    # ISO (year, week) per date -- plain Python over the date list (one
    # tuple per calendar day in range, cheap: no polars/joins involved).
    dates_list = per_date_all["date"].to_list()
    iso_weeks = [d.isocalendar()[:2] for d in dates_list]
    per_date_all = per_date_all.with_columns(
        pl.Series("iso_year", [w[0] for w in iso_weeks]),
        pl.Series("iso_week", [w[1] for w in iso_weeks]),
    )

    per_date = _shortlist_weeks(iso_weeks, max_candidate_weeks, per_date_all)

    if per_date.is_empty():
        return None

    valid_dates = _valid_dates(date_type, lon, lat, calendar, per_date)

    visits_df = _station_visits(trips_lf, routes_lf, route_types, stop_times_lf, stops_lf)
    daily_scores = _daily_scores(per_date, visits_df)

    if daily_scores.is_empty():
        # No service anywhere in the window -- best-effort fallback.
        fallback = sorted(valid_dates)
        return fallback[0] if fallback else sorted(per_date["date"].to_list())[0]

    return _best_day_of_best_week(daily_scores, per_date, valid_dates)
