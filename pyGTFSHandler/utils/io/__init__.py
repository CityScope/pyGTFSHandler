"""File-system-level GTFS IO: locating files inside a folder/zip, unzipping,
lazily scanning CSVs into polars, and the slower row-tolerant CSV parser
used when `check_files=True`.

Why this module exists and how it's organized:
-----------------------------------------------
- **Discovery/unzipping** (`search_file`, `unzip`, `preprocess_gtfs`,
  `MANDATORY_FILES`/`PREFERENTIAL_FILES`/`FILE_PAIRS`): finds a named GTFS
  file inside a folder (case-sensitive match first, falling back to a
  case-insensitive one), transparently unzips a `.zip` feed (handling both
  "files at the archive root" and "files nested one level under a single
  subfolder" layouts), and confirms a feed's mandatory files (or an
  acceptable alternative, e.g. `calendar.txt` *or* `calendar_dates.txt`) are
  present before anything is parsed.
- **Fast path** (`read_csv_lazy`/`read_csv_list`, in this same module):
  the common case (`check_files=False`, used once a feed's structure is
  already known-good) -- straight to `pl.scan_csv`, no per-row Python
  parsing.
- **Tolerant path** (`validate_and_load_csv`, `try_parse_line`,
  `detect_csv_format`): a slower, Python-level per-row parser used only when
  `check_files=True`, which tolerates ragged/malformed rows (wrong column
  count, garbage values in a typed column) by dropping just the offending
  row (with a warning) rather than failing the whole file, and can write a
  sibling `_errors.txt` alongside the source file with the excluded rows for
  inspection. It delegates per-value parsing rules (dates, times, route
  types, id-string normalization) to `gtfs_checker.py`, which has no
  awareness of files/paths at all -- keeping "how do I read a file" and
  "what does a valid value look like" as two separate concerns."""
import os
import csv
import re
import shutil
import zipfile
import unicodedata
import copy
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import polars as pl
from tqdm import tqdm
from .. import gtfs_checker
from .collisions import (  # noqa: F401
    DEFINING_FILES,
    compute_collision_registry,
)
from .csv_reading import (  # noqa: F401
    _has_balanced_quotes,
    detect_csv_format,
    read_csv_lazy,
    read_csv_list,
    try_parse_line,
    validate_and_load_csv,
)
from .gtfs_files import (  # noqa: F401
    FILE_PAIRS,
    ID_COLS,
    IMPLEMENTED_PARSERS,
    MANDATORY_COLS,
    MANDATORY_FILES,
    PREFERENTIAL_FILES,
    search_file,
    unzip,
)
from .preprocess import (  # noqa: F401
    preprocess_gtfs,
)
from .trip_filters import (  # noqa: F401
    service_and_route_ids_for_trips,
    trip_ids_touching_stops,
)
