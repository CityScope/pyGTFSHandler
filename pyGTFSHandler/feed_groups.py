"""Which feeds can be measured together on one day.

Each feed has its own best day (:func:`service_day.own_day`) and accepts every other day that keeps at least ``LEAST`` of its service.
The day accepted by most feeds makes the first group; the feeds left are grouped again in the same way.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from .service_day import DOUBLE, WEEKDAYS, YEARS_BACK, day_quality, own_day, public_holidays, seasonal

LEAST = 0.9    # of the service of the feed's own best day


def accepted_days(feed: Path, near: str, first: str, last: str, closed: Optional[set] = None, least: float = LEAST) -> pd.Series:
    """Service of the days on which a feed can be measured, as part of the service of its own best day.

    Args:
        feed: Folder of the feed.
        near: Preferred date.
        first: First day of the season looked at.
        last: Last day of the season.
        closed: Public holidays; default :func:`service_day.public_holidays`.
        least: Lowest part of the service of the best day.

    Returns:
        One value per accepted day; empty if the feed never runs. ``attrs["own_day"]`` is its best day.
    """
    year = pd.Timedelta(days=364)
    if closed is None:
        closed = public_holidays(feed, pd.Timestamp(first) - (2 * YEARS_BACK + 1) * year, pd.Timestamp(last) + year)
    best = own_day(feed, near, first, last, closed)
    if best is None:
        return pd.Series(dtype=float)
    days = pd.date_range(best - year, best + year)
    usual = days.dayofweek.isin(WEEKDAYS) & ~days.isin(closed)
    if not seasonal(pd.DatetimeIndex([best]))[0]:
        usual &= ~seasonal(days)
    days = days[(days == best) | usual]
    q = day_quality(feed, days)
    service = q["service"] / q["service"][best]
    out = service[(service >= least) & (q["double"] <= q["double"][best] + DOUBLE)].clip(upper=1.0)
    out.attrs["own_day"] = best
    return out


def _accepted(job: tuple) -> pd.Series:
    try:
        return accepted_days(*job)
    except Exception as exc:  # noqa: BLE001 - one broken feed does not stop the others
        out = pd.Series(dtype=float)
        out.attrs["error"] = repr(exc)[:200]
        return out


def group_days(accepted: dict[str, pd.Series]) -> pd.DataFrame:
    """Group feeds by a common day: again and again, the day accepted by most of the feeds left
    (then the one with most service, then the nearest to the best days of its feeds).

    Args:
        accepted: :func:`accepted_days` of each feed.

    Returns:
        ``feed``, ``group`` (0 is the largest), ``day`` and ``service`` (part of the service of the feed's own best day).
    """
    table = pd.DataFrame({k: v for k, v in accepted.items() if len(v)}).sort_index()
    far = pd.DataFrame({k: abs((table.index - v.attrs["own_day"]).days) for k, v in accepted.items() if len(v)}, index=table.index).where(table.notna())
    rows, group = [], 0
    while table.shape[1]:
        rank = pd.DataFrame({"feeds": table.notna().sum(axis=1), "service": table.sum(axis=1).round(6), "near": -far[table.columns].sum(axis=1)})
        day = rank.sort_values(["feeds", "service", "near"], ascending=False, kind="stable").index[0]
        members = table.loc[day].dropna()
        rows += [(feed, group, day, part) for feed, part in members.items()]
        table, group = table.drop(columns=members.index), group + 1
    return pd.DataFrame(rows, columns=["feed", "group", "day", "service"])


def feed_groups(feeds: Sequence[Path], near: str, first: str, last: str, least: float = LEAST, workers: int = 4) -> pd.DataFrame:
    """Groups of feeds that can be loaded together, with their service day.

    Args:
        feeds: Folders of the feeds.
        near: Preferred date.
        first: First day of the season looked at.
        last: Last day of the season.
        least: Lowest part of the service of its own best day a feed keeps.
        workers: Feeds read at once.

    Returns:
        :func:`group_days` with ``path``, ``own_day`` and ``error``; a feed that never runs has no group.
    """
    feeds = [Path(f) for f in feeds]
    year = pd.Timedelta(days=364)
    span = pd.Timestamp(first) - (2 * YEARS_BACK + 1) * year, pd.Timestamp(last) + year
    closed = [public_holidays(f, *span) for f in feeds]     # one after the other: the services asked limit their use
    jobs = [(f, near, first, last, c, least) for f, c in zip(feeds, closed)]
    if workers > 1 and len(feeds) > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            days = list(pool.map(_accepted, jobs))
    else:
        days = [_accepted(j) for j in jobs]
    table = pd.DataFrame({"feed": [str(f) for f in feeds], "own_day": [d.attrs.get("own_day") for d in days], "error": [d.attrs.get("error", "" if len(d) else "no service") for d in days]})
    groups = group_days({str(f): d for f, d in zip(feeds, days)})
    out = groups.merge(table, on="feed", how="right").rename(columns={"feed": "path"})
    out.insert(0, "feed", [Path(p).name for p in out["path"]])
    return out.sort_values(["group", "feed"], na_position="last").reset_index(drop=True)
