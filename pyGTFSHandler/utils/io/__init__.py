"""Find, unzip and read GTFS files.

- ``search_file`` (case-sensitive, then insensitive), ``unzip`` (files at the root or in one subfolder),
  ``preprocess_gtfs`` (mandatory files or alternatives present).
- ``read_csv_lazy``, ``read_csv_list``: ``pl.scan_csv``, for ``check_files=False``.
- ``validate_and_load_csv``, ``try_parse_line``, ``detect_csv_format``: row-by-row parser for
  ``check_files=True``; bad rows are dropped with a warning and can be written to ``_errors.txt``.
  Value rules come from ``gtfs_checker``.
"""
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
from .restore import (  # noqa: F401
    restore_feeds,
)
from .trip_filters import (  # noqa: F401
    service_and_route_ids_for_trips,
    trip_ids_touching_stops,
)
