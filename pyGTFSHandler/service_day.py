"""The day on which the service of a set of feeds is measured: the weekday on which most of them run as usual.

A feed covers a range of dates of its own. On a day outside the range of many feeds, or at the edge of it, part of the trips are missing without any error, so the day has to be chosen from the feeds.

    python -m pyGTFSHandler.service_day <folder of feed folders> [first day] [last day]
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .utils.headway_units import pandas_headway_seconds
from .utils.timetabled_frequencies import folder_is_timetable

WEEKDAYS = (1, 2, 3)     # Tuesday to Thursday
DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
YEARS_BACK = 3
USUAL_DAYS = 5           # a line's usual service is reached on at least so many days
ENOUGH = 0.6             # a season (or time of the year) with less of the service than this part of the best one is not used
FULL, DOUBLE = 0.95, 0.05   # of the days of the season: nearly all the service, and hardly more doubled departures than the best


def _read(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, dtype=str, skipinitialspace=True)
    t.columns = t.columns.str.replace("\ufeff", "").str.strip()
    return t.apply(lambda c: c.str.strip())


def _has(path: Path) -> bool:
    """Whether an optional file is there and not empty."""
    return path.is_file() and path.stat().st_size > 0


def _seconds(c: pd.Series) -> pd.Series:
    return c.str.split(":").map(lambda v: int(v[0]) * 3600 + int(v[1]) * 60 + int(v[2]))


def _frequency_runs(f: pd.DataFrame) -> pd.Series:
    """Departures of each trip of ``frequencies.txt``; rows without a headway are left out."""
    runs = (_seconds(f["end_time"]) - _seconds(f["start_time"])) / pandas_headway_seconds(f["headway_secs"])
    return runs.dropna().groupby(f["trip_id"]).sum()


def services_on(feed: Path, days: Sequence[pd.Timestamp]) -> list:
    """The set of service ids that run on each day (``calendar.txt`` and the additions and removals of ``calendar_dates.txt``)."""
    feed = Path(feed)
    cal = _read(feed / "calendar.txt") if _has(feed / "calendar.txt") else None
    ex = _read(feed / "calendar_dates.txt").groupby(["date", "exception_type"])["service_id"].agg(set) if _has(feed / "calendar_dates.txt") else {}
    out = []
    for d in days:
        key, on = d.strftime("%Y%m%d"), set()
        if cal is not None and len(cal):
            on = set(cal[(cal[d.day_name().lower()] == "1") & (cal["start_date"] <= key) & (cal["end_date"] >= key)]["service_id"])
        out.append((on | ex.get((key, "1"), set())) - ex.get((key, "2"), set()))
    return out


def trips_per_day(feed: Path, days: Sequence[pd.Timestamp]) -> np.ndarray:
    """Trips of one feed on each day (a trip repeated by ``frequencies.txt`` counts as often as it runs)."""
    feed = Path(feed)
    t = _read(feed / "trips.txt")[["trip_id", "service_id"]]
    t["n"] = 1.0
    if _has(feed / "frequencies.txt") and not folder_is_timetable(feed):
        f = _read(feed / "frequencies.txt")
        if len(f):
            runs = _frequency_runs(f)
            t["n"] = t["trip_id"].map(runs).fillna(1.0)
    n = t.groupby("service_id")["n"].sum()
    return np.array([n.reindex(list(on)).sum() for on in services_on(feed, days)], float)


def _one(job: tuple) -> tuple:
    feed, days = job
    try:
        return Path(feed).name, trips_per_day(feed, days)
    except Exception:  # noqa: BLE001 - a broken feed has no say in the day
        return Path(feed).name, np.zeros(len(days))


def coverage(feeds: Sequence[Path], first: str, last: str, workers: int = 8) -> pd.DataFrame:
    """Per weekday between two dates: ``feeds`` (share of the feeds that run at least 80 % of their usual weekday trips) and ``service`` (mean share of the usual trips, a feed weighted by the
    square root of its size)."""
    days = [d for d in pd.date_range(first, last) if d.dayofweek in WEEKDAYS]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        t = pd.DataFrame(dict(pool.map(_one, [(str(f), days) for f in feeds])), index=days).T
    usual = t.quantile(0.9, axis=1)
    t, usual = t[usual > 0], usual[usual > 0]
    part, w = t.div(usual, axis=0).clip(upper=1.0), np.sqrt(usual)
    return pd.DataFrame({"feeds": (part >= 0.8).mean(), "service": part.mul(w, axis=0).sum() / w.sum()})


def best_day(feeds: Sequence[Path], first: str, last: str) -> Optional[pd.Timestamp]:
    """The weekday with most of the usual service of the feeds (None when no feed runs)."""
    c = coverage(feeds, first, last)
    return None if c.empty or not c["service"].max() > 0 else c["service"].idxmax()


def _dates(c: pd.Series) -> pd.Series:
    """Dates as ``YYYYMMDD`` whatever their separators; what is no date becomes missing."""
    return pd.to_datetime(c.str.replace(r"[-/. ]", "", regex=True), format="%Y%m%d", errors="coerce")


def _departures(feed: Path) -> pd.DataFrame:
    """One row per trip: ``service_id, line`` (operator and public name, which survive a new version of the timetable), ``key`` (the same departure in two versions has the same key) and ``n``."""
    t = _read(feed / "trips.txt")
    r = _read(feed / "routes.txt").drop_duplicates("route_id").set_index("route_id") if _has(feed / "routes.txt") else pd.DataFrame()
    name = t["route_id"].copy() if "route_id" in t else pd.Series("", index=t.index)
    for c in ("route_long_name", "route_short_name"):
        if c in r:
            v = t["route_id"].map(r[c])
            name = v.where(v.notna() & (v != ""), name)
    if "agency_id" in r:
        name = t["route_id"].map(r["agency_id"]).fillna("") + "|" + name
    out = pd.DataFrame({"service_id": t["service_id"], "line": name, "key": t["trip_id"], "n": 1.0})
    if _has(feed / "frequencies.txt") and not folder_is_timetable(feed):
        f = _read(feed / "frequencies.txt")
        if len(f):
            runs = _frequency_runs(f)
            out["n"] = t["trip_id"].map(runs).fillna(1.0)
            return out      # trips repeated by headway have no departures of their own to compare
    if _has(feed / "stop_times.txt"):
        q = pd.read_csv(feed / "stop_times.txt", dtype=str, skipinitialspace=True, encoding="utf-8-sig", usecols=lambda c: c.strip() in ("trip_id", "departure_time", "stop_id", "stop_sequence"))
        q.columns = q.columns.str.strip()
        q["stop_sequence"] = pd.to_numeric(q["stop_sequence"], errors="coerce")
        q = q.sort_values(["trip_id", "stop_sequence"], kind="stable")
        a, b = q.drop_duplicates("trip_id").set_index("trip_id"), q.drop_duplicates("trip_id", keep="last").set_index("trip_id")
        key = a["departure_time"].str.strip().str.zfill(8) + "|" + a["stop_id"] + "|" + b["stop_id"].reindex(a.index)
        out["key"] = t["trip_id"].map(key).fillna(out["key"])
    return out


def _runs(feed: Path, services: pd.Index, days: pd.DatetimeIndex) -> np.ndarray:
    """Whether each service runs on each day (services x days)."""
    on = np.zeros((len(services), len(days)), bool)
    if _has(feed / "calendar.txt"):
        c = _read(feed / "calendar.txt")
        for k, a, b, week in zip(services.get_indexer(c["service_id"]), _dates(c["start_date"]), _dates(c["end_date"]), c[[d.lower() for d in DAY_NAMES]].eq("1").to_numpy()):
            if k >= 0 and pd.notna(a) and pd.notna(b):
                on[k] |= (days >= a) & (days <= b) & week[days.dayofweek]
    if _has(feed / "calendar_dates.txt"):
        c = _read(feed / "calendar_dates.txt")
        k, d = services.get_indexer(c["service_id"]), days.get_indexer(_dates(c["date"]))
        for kind, value in (("1", True), ("2", False)):
            u = (k >= 0) & (d >= 0) & c["exception_type"].eq(kind).to_numpy()
            on[k[u], d[u]] = value
    return on


def _span(feed: Path, used: set) -> tuple:
    """First and last date of the services that have trips and weekdays (a placeholder dated 9999 has none)."""
    out = []
    if _has(feed / "calendar.txt"):
        t = _read(feed / "calendar.txt")
        t = t[t[[d.lower() for d in DAY_NAMES]].eq("1").any(axis=1) & t["service_id"].isin(used)]
        out += [_dates(t["start_date"]), _dates(t["end_date"])]
    if _has(feed / "calendar_dates.txt"):
        t = _read(feed / "calendar_dates.txt")
        out.append(_dates(t.loc[t["exception_type"].eq("1") & t["service_id"].isin(used), "date"]))
    d = pd.concat(out).dropna() if out else pd.Series([], dtype="datetime64[ns]")
    return (d.min(), d.max()) if len(d) else (None, None)


def day_quality(feed: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Per day: ``service``, the mean over the feed's lines of the part of their usual departures that run (a line weighted by the square root of its size, so that one whose timetable has ended is
    seen in a large feed), and ``double``, the share of the trips that are the same departure in two timetables that overlap.

    A line's usual service is what it reaches on at least :data:`USUAL_DAYS` of the days, so a day with extra services does not set it."""
    feed = Path(feed)
    t = _departures(feed)
    services, lines = pd.Index(t["service_id"].dropna().unique()), pd.Index(t["line"].unique())
    on = _runs(feed, services, days)
    kinds, which = np.unique(on, axis=1, return_inverse=True)
    which = np.asarray(which).ravel()
    si, li = services.get_indexer(t["service_id"]), lines.get_indexer(t["line"])
    n, double = np.zeros((len(lines), kinds.shape[1])), np.zeros(kinds.shape[1])
    dep, size = pd.factorize(t["line"] + "|" + t["key"])[0], t["n"].to_numpy(float)
    for k in range(kinds.shape[1]):
        rows = np.flatnonzero((si >= 0) & kinds[np.maximum(si, 0), k])
        if len(rows):
            once = rows[np.unique(dep[rows], return_index=True)[1]]
            n[:, k] = np.bincount(li[once], size[once], len(lines))
            double[k] = 1 - size[once].sum() / size[rows].sum()
    n = n[:, which]
    ran = (n > 0).sum(axis=1)
    top = -np.sort(-n, axis=1)
    usual = top[np.arange(len(lines)), np.clip(np.minimum(USUAL_DAYS, (ran + 1) // 2) - 1, 0, None)] if len(days) else np.zeros(len(lines))
    ok = usual > 0
    w = np.sqrt(usual[ok])
    part = np.clip(n[ok] / usual[ok, None], 0, 1)
    service = pd.Series((part * w[:, None]).sum(axis=0) / max(w.sum(), 1e-9), index=days)
    service = np.minimum(service, service.where(service > 0).rolling(5, center=True, min_periods=1).median().fillna(0))     # a public holiday with more trips than its weeks is not usual
    return pd.DataFrame({"service": service, "double": double[which] if len(days) else double[:0]}, index=days)


def public_holidays(feed: Path, first: pd.Timestamp, last: pd.Timestamp) -> set:
    """The public holidays, of the country and of its region, where a feed's stops are (at the stop nearest their middle). Without an answer: none, with a warning."""
    from .utils.date_parsing import EPOCH, get_holidays
    from .utils.geocoding import get_country_region

    try:
        s = _read(Path(feed) / "stops.txt")[["stop_lat", "stop_lon"]].apply(pd.to_numeric, errors="coerce").dropna()
        s = s[(s.abs() > 0.01).any(axis=1)]
        lat, lon = s.iloc[int(((s - s.median()) ** 2).sum(axis=1).to_numpy().argmin())]
        country, region = get_country_region(float(lat), float(lon))
        days = [d for y in range(first.year, last.year + 1) for d in get_holidays(y, country, region)["date"].to_list()]
        return {pd.Timestamp(EPOCH) + pd.Timedelta(days=int(d)) for d in days}
    except Exception as exc:  # noqa: BLE001 - the choice goes on without them
        warnings.warn(f"no public holidays for {Path(feed).name}: {exc!r}")
        return set()


def seasonal(days: pd.DatetimeIndex) -> np.ndarray:
    """Days around Christmas and in July and August, whose service is seldom the usual one."""
    md = days.month * 100 + days.day
    return (md >= 1220) | (md <= 107) | ((md >= 701) & (md <= 831))


def own_day(feed: Path, near: str, first: str, last: str, closed: Optional[set] = None) -> Optional[pd.Timestamp]:
    """The day a feed is measured on, from its own calendars alone; None if it never runs on a working day.

    Candidates are Tuesdays to Thursdays (else Mondays, Fridays) of the season ``first``..``last`` and of the same season
    in the last :data:`YEARS_BACK` years, counted from the feed's end if it is outdated. In the latest season reaching
    :data:`ENOUGH` of the best :func:`day_quality`, the day nearest ``near`` with (nearly) all service and no doubled
    timetable wins. A feed idle in the season gets such a day of any time of year, outside holidays if possible; a public
    holiday (``closed``, default :func:`public_holidays`) only if the feed runs on nothing else.
    """
    feed, t0, year = Path(feed), pd.Timestamp(near), pd.Timedelta(days=364)     # whole weeks
    begin, end = _span(feed, set(_read(feed / "trips.txt")["service_id"]))
    if end is None:
        return None
    back = 0
    while begin < t0 and end < pd.Timestamp(first) - back * year:     # out of date: the seasons before its end
        back += 1
    days = pd.date_range(max(begin, t0 - (back + YEARS_BACK + 1) * year), min(end, max(t0, begin) + year))
    closed = public_holidays(feed, days[0], days[-1]) if closed is None and len(days) else closed or set()
    for weekdays in (WEEKDAYS, (0, 4)):
        d = days[days.dayofweek.isin(weekdays)]
        d = d[~d.isin(closed)] if (~d.isin(closed)).any() else d
        q = day_quality(feed, d) if len(d) else pd.DataFrame()
        q = q[q["service"] > 0] if len(q) else q
        if len(q):
            break
    else:
        return None

    def nearest(s: pd.DataFrame, to: pd.Timestamp) -> pd.Timestamp:
        s = s[s["double"] <= s["double"].min() + DOUBLE]
        s = s[s["service"] >= FULL * s["service"].max()]
        return min(s.index, key=lambda x: (abs((x - to).days), x))

    seasons = []
    for k in range(back + YEARS_BACK + 1):
        s = q[(q.index >= pd.Timestamp(first) - k * year) & (q.index <= pd.Timestamp(last) - k * year)]
        s = s[~seasonal(s.index)] if (~seasonal(s.index)).any() else s
        if len(s):
            seasons.append((s["service"].max(), s, t0 - k * year))
    if seasons and max(b for b, _, _ in seasons) >= ENOUGH * q["service"].max():
        most = max(b for b, _, _ in seasons)
        return next(nearest(s, to) for b, s, to in seasons if b >= ENOUGH * most)
    usual = q[~seasonal(q.index)]
    if len(usual) and usual["service"].max() >= ENOUGH * q["service"].max():
        q = usual
    return nearest(q, t0)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    today = pd.Timestamp.today().normalize()
    a = sys.argv[2] if len(sys.argv) > 2 else str((today - pd.Timedelta(days=90)).date())
    b = sys.argv[3] if len(sys.argv) > 3 else str((today + pd.Timedelta(days=60)).date())
    c = coverage(sorted(p for p in root.iterdir() if (p / "trips.txt").is_file()), a, b)
    print(c.round(3).to_string())
    print("best day:", c["service"].idxmax().date())
