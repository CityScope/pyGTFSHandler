"""Seconds from the ``headway_secs`` of `frequencies.txt`, which some feeds, or some operators inside a feed, give in minutes."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import polars as pl

IN_MINUTES = 20.0      # a value below it cannot be seconds: the feed has headways in minutes
SHORTEST = 60.0        # in such a feed, every value below it is in minutes
WHOLE_FEED = 120.0     # with a median below it, the whole feed is in minutes


def headway_seconds(column: str = "headway_secs", feed: Optional[str] = None) -> pl.Expr:
    """Headways in seconds; missing where there is no positive number.

    Args:
        column: The column with the headways.
        feed: Column that tells the feeds apart; None if all rows are of one feed.

    Returns:
        The expression, with the name of the column.
    """
    h = pl.col(column).cast(pl.Float64, strict=False)
    h = pl.when(h.is_finite() & (h > 0)).then(h)
    low, middle = h.min(), h.median()
    if feed is not None:
        low, middle = low.over(feed), middle.over(feed)
    minutes = (low < IN_MINUTES) & ((h < SHORTEST) | (middle < WHOLE_FEED))
    return pl.when(minutes).then(h * 60).otherwise(h).alias(column)


def pandas_headway_seconds(values: pd.Series) -> pd.Series:
    """:func:`headway_seconds` of the headways of one feed.

    Args:
        values: The headways, as numbers or text.
    """
    table = pl.DataFrame({"h": pd.to_numeric(values, errors="coerce").to_numpy(float)})
    return pd.Series(table.select(headway_seconds("h")).to_series().to_numpy(), index=values.index)
