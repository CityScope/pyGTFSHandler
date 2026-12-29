"""Shared pytest fixtures for the pyGTFSHandler test suite.

Small, single-purpose synthetic feeds are built inline in each test module
via `tests.gtfs_builder.write_gtfs` (a `tmp_path`-backed helper) rather than
checked-in static fixture folders -- this keeps a scenario's exact data next
to the assertions that depend on it and makes edge cases trivial to
construct. The only fixtures kept here are for the two real-world Sevilla
feeds under `tests/sevilla_data`, used by the `slow`-marked smoke tests that
exercise the full pipeline against real, large GTFS data.
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent
SEVILLA_DIR = TESTS_DIR / "sevilla_data"


@pytest.fixture
def tussam_zip(tmp_path) -> Path:
    matches = list(SEVILLA_DIR.glob("*TUSSAM*.zip"))
    if not matches:
        pytest.skip("Sevilla TUSSAM zip not present")
    return Path(shutil.copy(matches[0], tmp_path))   # the reader unzips next to the zip


@pytest.fixture
def metro_sevilla_zip(tmp_path) -> Path:
    matches = list(SEVILLA_DIR.glob("*Metro_Sevilla*.zip"))
    if not matches:
        pytest.skip("Sevilla Metro zip not present")
    return Path(shutil.copy(matches[0], tmp_path))   # the reader unzips next to the zip


def _unzipped(zip_path: Path, folder: Path) -> Path:
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(folder)
    return folder


@pytest.fixture
def tussam_dir(tussam_zip, tmp_path) -> Path:
    return _unzipped(tussam_zip, tmp_path / "TUSSAM")


@pytest.fixture
def metro_sevilla_dir(metro_sevilla_zip, tmp_path) -> Path:
    return _unzipped(metro_sevilla_zip, tmp_path / "Metro_Sevilla")
