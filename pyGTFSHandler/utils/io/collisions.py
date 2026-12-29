"""Id collisions between feeds."""
from pathlib import Path
from typing import Dict, List
import polars as pl
from tqdm import tqdm
from .. import gtfs_checker

from .csv_reading import (
    _has_balanced_quotes,
)
from .gtfs_files import (
    search_file,
)




# Maps each id namespace to the GTFS file(s) that authoritatively *define*
# it (as opposed to merely referencing it). Used by
# `compute_collision_registry` to build a cheap, id-column-only first pass
# over just those defining tables. `parent_station` deliberately has no
# entry of its own here -- it shares `stop_id`'s registry (see
# `compute_collision_registry`), since a `parent_station` value is itself
# just another `stop_id`.
DEFINING_FILES = {
    "stop_id": ["stops.txt"],
    "route_id": ["routes.txt"],
    "trip_id": ["trips.txt"],
    "service_id": ["calendar.txt", "calendar_dates.txt"],
    "shape_id": ["shapes.txt"],
    # agency.txt is not read anywhere else in this library today (no
    # `Agency` component/model), so routes.txt -- the only place
    # `agency_id` actually appears -- doubles as its defining table.
    "agency_id": ["routes.txt"],
}


def compute_collision_registry(
    gtfs_dir: List,
    min_file_id: int = 0,
    check_files: bool = True,
) -> Dict[str, pl.DataFrame]:
    """Find ids used by more than one feed, per id namespace.

    Ids are normalised as the real reads do, so suffixing decisions agree.

    Args:
        gtfs_dir: Feed folders loaded together.
        min_file_id: ``file_id`` of the first folder; above 0 nothing is computed.
        check_files: Normalise ids as a checked read does.

    Returns:
        ``{namespace: DataFrame of colliding ids}``; ``{}`` for a single folder.
    """
    if len(gtfs_dir) <= 1 or min_file_id > 0:
        return {}

    registry: Dict[str, pl.DataFrame] = {}
    pbar = tqdm(
        total=len(DEFINING_FILES) * len(gtfs_dir),
        desc="[gtfs] scanning feeds for id collisions",
        unit="dir",
        mininterval=1.0,
    )
    for id_col, files in DEFINING_FILES.items():
        parts = []
        for i, d in enumerate(gtfs_dir):
            file_id = i + min_file_id
            pbar.set_description(
                f"[gtfs] scanning feed {i + 1}/{len(gtfs_dir)}: {Path(d).name} ({id_col})"
            )
            pbar.update(1)
            for fname in files:
                p = search_file(str(d), fname)
                if p is None:
                    continue
                try:
                    quote_char = '"' if _has_balanced_quotes(p) else None
                    lf = pl.scan_csv(p, infer_schema=False, raise_if_empty=False, truncate_ragged_lines=True, quote_char=quote_char)
                    if check_files:
                        # Same normalization `read_csv_lazy` applies (column
                        # name + string value normalization, including the
                        # whitespace-trim that matters for id columns) --
                        # see the docstring above for why this must match
                        # exactly, not just approximately (e.g. a bare
                        # `.str.strip_chars()` here would miss the internal
                        # `\s+` -> `_` and diacritic-folding rules that
                        # `read_csv_lazy` also applies to these same ids).
                        lf = gtfs_checker.normalize_df(lf)
                    cols = lf.collect_schema().names()
                except Exception:
                    continue
                if id_col not in cols:
                    continue
                part = (
                    lf.select(pl.col(id_col).cast(pl.Utf8))
                    .filter(pl.col(id_col).is_not_null() & (pl.col(id_col) != ""))
                    .unique()
                    .with_columns(pl.lit(file_id).alias("file_id"))
                )
                parts.append(part)

        if not parts:
            continue

        combined = pl.concat(parts).unique()
        collisions = (
            combined.group_by(id_col)
            .agg(pl.col("file_id").n_unique().alias("n_files"))
            .filter(pl.col("n_files") > 1)
            .select(id_col)
            .collect()
        )
        if collisions.height > 0:
            registry[id_col] = collisions

    pbar.close()
    return registry
