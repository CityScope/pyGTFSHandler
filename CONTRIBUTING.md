# Contributing

For people and AI agents changing pyGTFSHandler.

## 1. What goes in this package

In: reading, checking and analysing GTFS; finding and downloading feeds; OSM stations; maps of feeds.

Layers (dependencies only point down, never up or sideways):

`geohierarchy` < `pygeofeatures` | `fancymaps` < `pyCensus` | `pyGTFSHandler` < `UrbanAccessAnalyzer` < `transitLOS` < `TransitLOSStudies`

| Code | Goes to |
|---|---|
| Areas, H3, resampling, buffers, caching, safe names | `geohierarchy` |
| Census, land use, transit shares | `pyCensus` (never import it here, nor it us) |
| General maps | `fancymaps` |
| Streets, isochrones, access | `UrbanAccessAnalyzer` |
| Scores, fits, scenarios | `transitLOS` |
| One study's code, hand-made feeds or lists | `TransitLOSStudies` |

Check `pyproject.toml` before adding a dependency.

## 2. Structure

| Path | What |
|---|---|
| `pyGTFSHandler/feed/` | `Feed`: loading, joining, concatenating |
| `pyGTFSHandler/models/` | one class per GTFS table, plus frequencies and `shapes/` |
| `pyGTFSHandler/analysis/` | filtering, edges, route levels, `stops/` (headway, speed, intensity) |
| `pyGTFSHandler/representative_date.py` | typical day of a loaded feed |
| `pyGTFSHandler/service_day.py`, `feed_groups.py` | day of each feed folder, feeds that can share a day |
| `pyGTFSHandler/utils/` | `io/` (reading, repair), stop patterns, feed conflicts, dedupe, stacking, parsing |
| `pyGTFSHandler/maps/`, `plots/` | feed maps and plots |
| `pyGTFSHandler/cache.py` | cache folder |
| `pyGTFSHandler/downloaders/` | `base.py`, worldwide catalogues (modules), one package per country |
| `pyGTFSHandler/downloaders/utils/` | shared downloader helpers |
| `tests/`, `tests/downloaders/` | pytest |
| `examples/` | notebooks; git keeps them without outputs |
| `docs/` | guides, `theory/`, `methodology/`, `gen_api.py` (API pages) |
| `tools/check_large_files.py` | size check (pre-commit and GitHub) |
| `tools/docs_outputs.py` | outputs of the notebooks and result pages, kept in the release `docs-outputs` |

Finding and building feeds for an area: `docs/methodology/new_area_gtfs_agent_guide.md`.

## 3. Set up and test

```bash
uv sync --extra dev                                   # Python >= 3.11
uv run python tools/check_large_files.py --install    # git hook: large files
uv run pytest                                         # all tests
uv run pytest -m "not slow and not network"           # skip the real Sevilla feeds
PTLOS_LIVE_TESTS=1 uv run pytest -m live              # real web calls
uv run --extra docs mkdocs build --strict             # docs
python3 tools/check_large_files.py --hard             # what GitHub runs
```

| Marker | Meaning |
|---|---|
| `slow` | real Sevilla feeds (`tests/sevilla_data/`) |
| `network` | real external API |
| `live` | real web call; also skipped unless `PTLOS_LIVE_TESTS=1` (add the `skipif`, see `tests/test_france.py`) |

`osm` extra: needed to read `.osm.pbf` files.
Files over 10 MB are refused once, over 49 MB always.

## 4. Standards

### Only in this package

- `models/` one class per GTFS table; `analysis/` computes; `downloaders/` finds and fetches and never analyses.
- What two downloaders need goes in `downloaders/utils/`.
- Keys only through `get_api_key`. No Overpass: read the `.osm.pbf`.
- Synthetic feeds for tests: `tests/gtfs_builder.write_gtfs`.

<!-- shared standards: the same text in every repository -->

### Organising modules

- One folder per topic, one purpose per file. A name says what is inside: `h3_convolution.py`, not `helpers2.py`.
- Folders inside a package are layers too: general modules never import the specific ones, and no two modules import each other.
- `__init__.py` is the facade: a docstring that lists the modules, the public imports and `__all__`. No logic.
- Public functions first in the file, private helpers (`_name`) next to the function that uses them. Another module never imports a `_name`: make it public or move it.
- Keep apart: reading and downloading, computing, drawing, writing. Computing functions take tables and return tables.
- Country, city or source differences are data (a schema, a table, a settings object), not `if country == ...` in general code.
- A file near 1,000 lines becomes a folder with one file per topic and the same public names.
- New module: code file, its line in the facade, its test file, its docs. Then its row in *Structure* above.

### Code

| Topic | Practice |
|---|---|
| Size | files under about 1,000 lines, functions under about 100; a function does one thing |
| Names | full words in `snake_case`, classes in `CamelCase`, constants in `UPPER_CASE`; the unit at the end: `radius_m`, `headway_min`, `area_km2` |
| Types | on every argument and return value |
| Arguments | explicit, with safe defaults; more than about 6: a dataclass; never a mutable default |
| State | no global that changes; no environment variable, file or network read at import |
| Errors | fail early with a message that names the value and what was expected; never `except: pass`; catch only the error you expect |
| Missing data | absent or null, never 0 and never invented |
| Tables | Polars first, lazy or by columns; pandas only where a library needs it (GeoDataFrames); no Python loop over rows |
| Geometry | the coordinate system is explicit; distances and areas in a metric one, never in degrees |
| Buffers on cells | convolution on H3 (`geohierarchy.h3_convolution`), not geometric buffers |
| Speed | measure before optimising; GPU and compiled code optional, with a CPU path that gives the same numbers |
| Memory | process by chunks; write a table to a temporary name and rename it, so an interrupted run leaves no broken file |
| Randomness | a fixed seed as an argument |
| Messages | `logging` or `warnings` in library code; `print` only in scripts |
| Reuse | search this package and the ones below first; one implementation of each thing |
| Refactors | same results before and after; change every caller, leave no alias, wrapper or commented-out code |
| Paths and cache | `pathlib`; cache folder from an argument, an environment variable or a temporary folder; nothing hard-coded |
| Web | at least 0.5 s between calls, cached, with retries; stop when a site refuses |
| Dependencies | in `pyproject.toml`, heavy or rare ones as an extra imported inside the function; `uv.lock` updated |

Check: `uvx ruff check --select E9,F <changed files>` gives no new error.

### Docstrings and comments

Every module, class and public function has a Google docstring; private ones, one line.

```python
def walk_time(distance_m: float, speed_kmh: float = 5.0) -> float:
    """Minutes to walk a distance.

    Args:
        distance_m: Distance along the street, in metres.
        speed_kmh: Walking speed, in km/h.

    Returns:
        Time in minutes.

    Raises:
        ValueError: ``speed_kmh`` is not positive.
    """
    if speed_kmh <= 0:
        raise ValueError(f"speed_kmh must be positive, got {speed_kmh}")
    return 60 * distance_m / (1000 * speed_kmh)
```

- First line: what it does, in one sentence. Then only what the name and the types do not say: units, columns of a table, files written, a method's reference.
- For tables: the required columns and the ones returned.
- Comments give the reason for something unexpected. No dates, authors, history, or repetition of the code.

### Files

| Kind | Where |
|---|---|
| code, docs, small settings, small test data | tracked |
| downloads | the cache, never the repository |
| results, maps, figures, logs | untracked output folders |
| keys, passwords, server names, local paths | never, not even in a notebook output |
| private notes | `*.local.md`, ignored by git |

UTF-8, LF line ends, lower-case names without spaces. Over 10 MB a commit is refused once, over 49 MB always.

### Documentation

Markdown in `docs/`, built with Material for MkDocs.

| Page | Content |
|---|---|
| `README.md` | one line of purpose, install, table of Colab examples, link to the docs |
| `docs/index.md` | what the package is for, where to start |
| `docs/getting-started/` | installation, first result in a few lines |
| `docs/guide/` | how to do one thing per page, with code that runs |
| `docs/theory/` | formulas, meaning of each symbol, assumptions, defaults, references (`references.md`) |
| API reference | written by `docs/gen_api.py` from the docstrings; never by hand |
| `examples/*.ipynb` | Colab badge, install cell, **Area**, **Parameters**, one short text per step with its table or plot, map, download; runs by default in Cambridge, Massachusetts; run it before the upload of its outputs |

Git keeps the notebooks without outputs; the outputs and result pages are in the release `docs-outputs`, which the docs are built from.

```bash
uv tool install nbstripout && nbstripout --install   # once per clone: outputs stay on your disk, not in git
python3 tools/docs_outputs.py fetch                  # outputs of the release, to build the docs
python3 tools/docs_outputs.py upload                 # after running a notebook (needs `gh auth login`), before the push
```

A new page goes in `nav` of `mkdocs.yml`.

- Plain words, short sentences, tables, one idea per line. What it does now, not how it came to be. No praise, no repetition.
- A change of behaviour, argument or column changes its docs in the same pull request.
- Every link, path and command in the docs has been tried. `mkdocs build --strict` passes without warnings.

### Tests

- One `tests/test_<module>.py` per module, on small synthetic data whose right answer you can work out by hand.
- No network and no untracked file. A test that needs the network is marked and skipped by default.
- A bug fix comes with the test that failed before it. Test the edges: empty table, one row, nulls, border of the area.
- Slow tests are split so that they can run in parallel. A skipped test says why.

### Git

- Branch from `main`, one subject per pull request, a title that says what changes for the user.
- Do not mix a refactor with a change of results.

<!-- end of the shared standards -->

## 5. Adding a downloader

### File

| Source | Place |
|---|---|
| Worldwide catalogue | `pyGTFSHandler/downloaders/<source>.py` |
| Country or region portal | `pyGTFSHandler/downloaders/<country>/<source>.py` and `<country>/__init__.py` |
| Fixed list of feeds for a country | `<country>/feeds.py` + `<country>/data/feeds.csv`, subclass of `downloaders.poland.feed_list.FeedListDownloader` (see `czechia/`) |

### Class

```python
"""Country: what the portal is, its URL, licence."""
from typing import List, Optional

from ..base import BaseGTFSDownloader
from ..utils.aoi import AOIType, bbox_from_aoi
from ..utils.http import request_json
from ..utils.models import GTFSFeedMetadata

API = "https://example.org/api/datasets"


class MyPortalDownloader(BaseGTFSDownloader):
    """The feeds of My Portal."""

    SOURCE_NAME = "my_portal"          # id, and name in the keys file
    API_KEY_ENV_VAR = "MY_PORTAL_KEY"  # "" without a key

    def search_feeds(self, aoi: Optional[AOIType] = None) -> List[GTFSFeedMetadata]:
        """Current feeds of the portal.

        Args:
            aoi: Area of interest (lon/lat); None = all.

        Returns:
            One entry per GTFS file.
        """
        params = {}
        if aoi is not None:
            params["bbox"] = ",".join(map(str, bbox_from_aoi(aoi)))  # min_lon, min_lat, max_lon, max_lat
        rows = request_json("GET", API, params=params)
        return [
            GTFSFeedMetadata(id=str(r["id"]), download_url=r["url"], name=r.get("name"), provider=r.get("operator"),
                             country_code="XX", source=self.SOURCE_NAME, raw=r)
            for r in rows
        ]
```

### Interface

| Item | Rule |
|---|---|
| `search_feeds` | metadata only, downloads no feed; current feeds by default |
| `download_feeds(feeds, download_folder, overwrite=False, unzip=True)` | inherited; override only for special needs, same signature, return paths |
| Constructor | `BaseGTFSDownloader(api_key=None)` sets `self.api_key` |
| `id` | stable and unique in the source |
| `download_url` | direct link to the GTFS zip; empty = skipped |
| `name`, `provider`, `country_code` | when known; ISO 3166-1 alpha-2 |
| `source` | `self.SOURCE_NAME` |
| `raw` | the portal's record (licence, service dates) |

### Behaviour

| Topic | Rule |
|---|---|
| Area | filter with `bbox_from_aoi`; if the portal cannot, filter its list by each feed's box |
| File names | `build_feed_filename` keeps 10 characters each of id, name, provider: the stem must differ between feeds, or the second is taken as already downloaded |
| Stop box | `download_feeds` writes `feed_bbox.json` (or `<name>.zip.bbox.json`); own download code calls `utils.feed_bbox.write_feed_bbox` |
| Downloads | `utils.download.download_feeds` (accepts `headers=` for authentication); at most 2 at once per server |
| Cache | catalogues go to `get_cache_dir("my_portal")` or a `cache_dir` argument, with a maximum age |
| Throttling | wait >= 0.5 s between calls of your own loops; the shared helpers do not add it |
| Keys | `get_api_key(SOURCE_NAME, api_key, API_KEY_ENV_VAR)`: argument, environment variable, then `~/.config/ptlos/api_keys.json` |
| Missing key | raise an error naming the key and the sign-up page |
| New key | add to `api_keys.example.json` and the table in the area guide, section 5 |
| Feeds only a person can get | do not bypass logins or licences; raise or log the URL, file and target folder |
| Feeds built by code | builder next to the downloader, output only to the caller's folder |
| Hand-made lists | stay in the study repository; take their path as an argument |

### Register, test, document

1. Export the class in `<country>/__init__.py` with `__all__`. Country packages are imported automatically.
2. A worldwide module is imported and added to `__all__` in `downloaders/__init__.py`, and listed in its docstring.
3. A packaged data file must match `[tool.setuptools.package-data]` in `pyproject.toml`.
4. Write `tests/test_<country>.py` or `tests/downloaders/test_<source>.py`: saved or hand-made answers, monkeypatched HTTP calls. Check kept and dropped feeds, metadata fields, missing key.
5. API pages come from docstrings. Add the official portal to the area guide, section 1; the docs build must pass.
6. Check coverage of a test area against OpenStreetMap:

```bash
uv run --extra osm python -m pyGTFSHandler.downloaders.utils.coverage_check \
    --feeds FEED_DIR [FEED_DIR ...] --bbox S W N E --osm region.osm.pbf --out report.json
```

`--bbox` here is south, west, north, east.

## 6. Changing the reader, a model or a metric

| Change | Where |
|---|---|
| Loading and joins | `feed/loading.py` |
| Calendar, frequencies, stop times | `models/calendar.py`, `models/frequencies.py`, `models/stop_times.py` |
| Shapes and bearings | `models/shapes/` |
| Stop patterns, directions, feed conflicts | `utils/stop_patterns.py`, `utils/feed_conflicts.py`, `feed/patterns.py` |
| File repair | `utils/io/` |
| Metric per stop or segment | `analysis/`; exposed as a `Feed` method through its mixins |
| Map or export | `maps/` |

* `feed/loading.py` is near the size limit: add new logic in its own module.
* Add a synthetic test that fails without the change: `frequencies.txt`, times past 24:00, colliding ids across feeds, missing files or times, as relevant.
* Refactors: compare outputs before and after with `polars.testing.assert_frame_equal` on `feed.lf` and the metric tables; they must be equal.
* Results must not depend on the run (`tests/test_determinism.py`).
* Intended result changes: state what changes and why in the pull request; update `docs/theory/` or `docs/methodology/`.
* A new public metric needs a docstring with units and a test with a hand-computed value.

## 7. Before a pull request

- [ ] tests pass; new tests run without network
- [ ] `mkdocs build --strict` passes if docs or docstrings changed
- [ ] same results before and after a refactor
- [ ] no upward or sideways import, no duplicated helper
- [ ] no keys, local paths, server names, data, GTFS, maps or results (`git status`)
- [ ] large-file check passes
- [ ] not verified items are stated
