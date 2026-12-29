# -*- coding: utf-8 -*-
"""Helpers specific to the Spanish NAP downloader (`downloaders.spain.nap`).

These functions are not reused by any other downloader (unlike
`downloaders.utils`, which holds source-agnostic helpers), which is why
they live under `downloaders/spain/` instead: they deal with NAP-specific
concerns -- parsing the flexible date formats accepted by NAP's
`find_files`, and stitching together consecutive historic NAP GTFS
publications (`calendar.txt`/`calendar_dates.txt` trimming) ahead of
`pyGTFSHandler.utils.stack_gtfs.historic_stack`.
"""

import csv
import os
import warnings
from datetime import date, datetime, timedelta
from typing import List, Optional, Tuple, Union

import pandas as pd

from ...utils.gtfs_checker import normalize_string


def input_date(
    start_date: Optional[Union[str, date, datetime]],
    end_date: Optional[Union[str, date, datetime]],
) -> Tuple[Optional[datetime], Optional[datetime]]:
    """Normalize NAP's flexible start/end date inputs into `datetime`s.

    Accepts `None`, the literal string `"today"`, `date`/`datetime`
    objects, or strings in `%d%m%Y` or `%d-%m-%Y` format. If only one of
    `start_date`/`end_date` is given, the other is filled in with the same
    value.

    Args:
        start_date: Start date, in any of the accepted forms, or `None`.
        end_date: End date, in any of the accepted forms, or `None`.

    Returns:
        A tuple `(start_date, end_date)` of `datetime` objects, or
        `(None, None)` if both inputs were `None`.
    """
    if end_date is None:
        end_date = start_date
    elif start_date is None:
        start_date = end_date

    if start_date is None and end_date is None:
        return None, None

    if start_date == "today":
        start_date = datetime.now().strftime("%d-%m-%Y")
    if end_date == "today":
        end_date = datetime.now().strftime("%d-%m-%Y")

    if isinstance(start_date, date) and not isinstance(start_date, datetime):
        start_date = datetime.combine(start_date, datetime.min.time())
    if isinstance(end_date, date) and not isinstance(end_date, datetime):
        end_date = datetime.combine(end_date, datetime.min.time())

    if isinstance(start_date, str):
        try:
            start_date = datetime.strptime(start_date, "%d%m%Y")
        except ValueError:
            start_date = datetime.strptime(start_date, "%d-%m-%Y")

    if isinstance(end_date, str):
        try:
            end_date = datetime.strptime(end_date, "%d%m%Y")
        except ValueError:
            end_date = datetime.strptime(end_date, "%d-%m-%Y")

    return start_date, end_date


def _sniff_separator(path: str) -> str:
    """Detect the CSV delimiter used by a GTFS text file.

    Args:
        path: Path to the CSV/GTFS text file.

    Returns:
        The detected delimiter character.
    """
    with open(path, "r") as f:
        sample = f.read(1024)
        dialect = csv.Sniffer().sniff(sample)
    return dialect.delimiter


def resolve_publication_start_date(
    calendar_path: Optional[str],
    calendar_dates_path: Optional[str],
    candidate_date: datetime,
) -> datetime:
    """Service start date to use for a historic publication.

    Args:
        calendar_path: Its ``calendar.txt``, or None.
        calendar_dates_path: Its ``calendar_dates.txt``, or None.
        candidate_date: Publication date.

    Returns:
        ``candidate_date`` if inside the feed's service dates or none can be read, else the first service date.
    """
    min_date, max_date = None, None

    if calendar_path and os.path.isfile(calendar_path):
        sep = _sniff_separator(calendar_path)
        df = pd.read_csv(calendar_path, dtype=str, sep=sep)
        df = df.rename(columns={c: normalize_string(c) for c in df.columns})
        if len(df) and "start_date" in df.columns and "end_date" in df.columns:
            starts = pd.to_datetime(df["start_date"], format="%Y%m%d", errors="coerce")
            ends = pd.to_datetime(df["end_date"], format="%Y%m%d", errors="coerce")
            if starts.notna().any():
                min_date = starts.min() if min_date is None else min(min_date, starts.min())
            if ends.notna().any():
                max_date = ends.max() if max_date is None else max(max_date, ends.max())

    if calendar_dates_path and os.path.isfile(calendar_dates_path):
        sep = _sniff_separator(calendar_dates_path)
        df = pd.read_csv(calendar_dates_path, dtype=str, sep=sep)
        df = df.rename(columns={c: normalize_string(c) for c in df.columns})
        if len(df) and "date" in df.columns:
            dates = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
            if dates.notna().any():
                min_date = dates.min() if min_date is None else min(min_date, dates.min())
                max_date = dates.max() if max_date is None else max(max_date, dates.max())

    if min_date is None or max_date is None:
        return candidate_date

    if min_date <= candidate_date <= max_date:
        return candidate_date

    return min_date.to_pydatetime()


def process_calendar(
    path: str,
    file_date: datetime,
    possible_dates: List[datetime],
    day_separation: int,
    calendar_path: str,
) -> Tuple[Optional[int], datetime]:
    """Trim a historic ``calendar.txt`` so it ends before the next publication.

    Args:
        path: Source ``calendar.txt``.
        file_date: Publication date.
        possible_dates: Later publication dates, in order.
        day_separation: Minimum days a publication stays valid.
        calendar_path: Where to write the result.

    Returns:
        ``(next_index, min_end_date)``: next publication in ``possible_dates`` (or None) and the cut date.
    """
    sep = _sniff_separator(path)
    df = pd.read_csv(path, dtype=str, sep=sep)
    df = df.rename(columns={c: normalize_string(c) for c in df.columns})
    df["start_date"] = df["start_date"].astype(int)
    df["end_date"] = df["end_date"].astype(int)
    date_int = int(file_date.strftime("%Y%m%d"))
    df["start_date"] = df["start_date"].apply(lambda x: min(x, date_int))

    if len(possible_dates) == 0:
        return None, file_date

    min_end_date = pd.to_datetime(df["end_date"].astype(str), format="%Y%m%d").min()
    min_end_date = min(file_date + timedelta(days=day_separation), min_end_date)
    min_end_date = min_end_date + timedelta(days=1)

    next_index = None
    for i in range(len(possible_dates)):
        if possible_dates[i] <= min_end_date:
            next_index = i
        else:
            break

    if next_index is not None:
        end_date = possible_dates[next_index]
        end_date_int = int((end_date - timedelta(days=1)).strftime("%Y%m%d"))
        if end_date > file_date:
            df["end_date"] = df["end_date"].apply(lambda x: min(x, end_date_int))
        else:
            df["end_date"] = df["end_date"].apply(lambda x: min(x, date_int))
        df.to_csv(calendar_path, index=False, sep=sep)
        return next_index, min_end_date

    df = df[df["start_date"] <= df["end_date"]]
    df.to_csv(calendar_path, index=False, sep=sep)
    return None, min_end_date


def process_calendar_dates(
    path: str,
    file_date: datetime,
    possible_dates: List[datetime],
    day_separation: int,
    calendar_dates_path: str,
    next_index: Optional[int] = None,
    has_calendar: bool = True,
) -> Tuple[Optional[int], Optional[datetime]]:
    """Trim a historic ``calendar_dates.txt`` to the same period.

    Args:
        path: Source ``calendar_dates.txt``.
        file_date: Publication date.
        possible_dates: Later publication dates, in order.
        day_separation: Minimum days a publication stays valid.
        calendar_dates_path: Where to write the result.
        next_index: Index already chosen by ``process_calendar``.
        has_calendar: Whether the publication has ``calendar.txt`` (for a warning).

    Returns:
        ``(next_index, cutoff_date)`` as in ``process_calendar``.
    """
    sep = _sniff_separator(path)
    df = pd.read_csv(path, dtype=str, sep=sep)
    df = df.rename(columns={c: normalize_string(c) for c in df.columns})
    df["date"] = df["date"].astype(int)
    date_int = int(file_date.strftime("%Y%m%d"))
    df = df[df["date"] >= date_int]

    if next_index is not None:
        end_date = possible_dates[next_index]
        end_date_int = int((end_date - timedelta(days=1)).strftime("%Y%m%d"))
        df = df[df["date"] <= end_date_int]
        df.to_csv(calendar_dates_path, index=False, sep=sep)
        return next_index, end_date

    df["exception_type"] = df["exception_type"].astype(int)
    dates = pd.to_datetime(
        df.loc[df["exception_type"] == 1, "date"].astype(str), format="%Y%m%d"
    )
    if len(dates) == 0:
        if not has_calendar:
            warnings.warn(
                f"File {path.replace('calendar_dates.txt', '')} has no calendar.txt, "
                "and calendar_dates.txt has no exception_type 1 rows, so it has no "
                "service dates."
            )
        if next_index is not None and next_index < (len(possible_dates) - 1):
            return next_index + 1, None
        return None, None

    counts = dates.value_counts()
    max_count = counts.max()
    candidates = counts[counts == max_count].index
    min_end_date = candidates.max()
    min_end_date = min(file_date + timedelta(days=day_separation), min_end_date)
    min_end_date = min_end_date + timedelta(days=1)

    new_index = None
    for i in range(len(possible_dates)):
        if possible_dates[i] <= min_end_date:
            new_index = i
        else:
            break

    if new_index is not None:
        end_date = possible_dates[new_index]
        end_date_int = int((end_date - timedelta(days=1)).strftime("%Y%m%d"))
        if end_date > file_date:
            df = df[df["date"] <= end_date_int]
        else:
            df = df[df["date"] <= date_int]
        df.to_csv(calendar_dates_path, index=False, sep=sep)
        return new_index, min_end_date

    df.to_csv(calendar_dates_path, index=False, sep=sep)
    return None, min_end_date
