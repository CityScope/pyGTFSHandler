import tempfile
from pathlib import Path

import geohierarchy.cache as ghc

from pyGTFSHandler.cache import get_cache_dir


def test_resolution(monkeypatch, tmp_path):
    monkeypatch.setattr(ghc, "_root", None)
    monkeypatch.delenv(ghc.CACHE_ENV_VAR, raising=False)
    assert get_cache_dir("g", create=False) == Path(tempfile.gettempdir()) / "geohierarchy-cache" / "pygtfshandler" / "g"
    monkeypatch.setenv(ghc.CACHE_ENV_VAR, str(tmp_path))
    assert get_cache_dir("g") == tmp_path / "pygtfshandler" / "g" and (tmp_path / "pygtfshandler" / "g").is_dir()
    assert get_cache_dir("g", tmp_path / "x", create=False) == tmp_path / "x"
