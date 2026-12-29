# pyGTFSHandler

Fast GTFS handling: feeds, headways, speeds and maps.

```bash
pip install "pygtfshandler @ git+https://github.com/CityScope/pyGTFSHandler.git"
```

## Try it

Nothing to install: each notebook installs the package and downloads its data on Google Colab.

| Notebook | |
|---|---|
| Cambridge: headway and speed | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CityScope/pyGTFSHandler/blob/main/examples/cambridge_headway_and_speed.ipynb) |
| Headway and direction: methodology | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CityScope/pyGTFSHandler/blob/main/examples/headway_and_direction_methodology.ipynb) |

Documentation and API reference: https://cityscope.github.io/pyGTFSHandler/

---

**A Python package to download, load, and pre-process GTFS public transport timetable files, built on [Polars](https://pola.rs) for speed.**

`pyGTFSHandler` loads one or more [GTFS](https://gtfs.org/) (General Transit Feed Specification) static feeds into a single, denormalized `Feed` object and gives you:

- Fast, lazy loading of large GTFS feeds using Polars `LazyFrame`s.
- Geographic filtering of stops/trips to an Area of Interest (AOI).
- Date-range, time-range, `route_type`, and id-based filtering.
- Expansion of `frequencies.txt`-defined trips into concrete departures.
- Stop patterns, `direction_id` from them, and speed and headway at stops and edges.
- Several feeds: a service that two feeds publish is counted once, competitors stay; a service day per feed, feeds that can share a day.
- Interactive Leaflet route maps.
- Downloaders for the [Mobility Database](https://mobilitydatabase.org/), [TransitLand](https://www.transit.land/), and Spain's NAP open-data portal (with room to add more sources).

Full docs (API reference, methodology notes, runnable example notebooks): **https://CityScope.github.io/pyGTFSHandler/**

## Installation

```bash
pip install git+https://github.com/CityScope/pyGTFSHandler.git
```

Optional extras:

```bash
pip install "pyGTFSHandler[plot]"      # matplotlib/folium/plotly/streamlit map & plotting helpers
pip install "pyGTFSHandler[geocoding]" # geopy-based geocoding/reverse-geocoding helpers
pip install "pyGTFSHandler[docs]"      # build the documentation site locally
```

This project uses [uv](https://docs.astral.sh/uv/) for development; from a clone of the repo:

```bash
uv sync --extra docs --extra plot --extra dev
```

## Quickstart

```python
from pyGTFSHandler import Feed

# Load one or more GTFS directories/zips into a single Feed
feed = Feed(
    gtfs_dirs="path/to/gtfs_folder",   # or a list of paths, one per feed
    stop_group_distance=20,             # merge stops within 20m into one parent_station
)

# Interactive route/timetable map for a given service date
from pyGTFSHandler.maps import route_map
m = route_map(feed, date="2024-05-06")

# Headway (mean interval between trips) at every stop, grouped by geometric direction
headway = feed.get_headway_at_stops(
    date="2024-05-06",
    by="shape_direction",
)
```

`feed.lf` is a single Polars `LazyFrame` joining `stops.txt`, `stop_times.txt`, `trips.txt`, `routes.txt`, `calendar.txt`/`calendar_dates.txt` and `shapes.txt` into one denormalized schedule table, ready for your own analysis.

## Downloading GTFS feeds

```python
from pyGTFSHandler.downloaders import MobilityDatabaseDownloader

downloader = MobilityDatabaseDownloader()  # or api_key=..., falls back to env var
feeds = downloader.search_feeds(country_code="ES")
downloader.download_feeds(feeds, download_folder="path/to/download")
```

`TransitLandDownloader`, and Spain's `downloaders.spain.NAPDownloader` follow the same interface. API keys/secrets are resolved from an explicit `api_key` argument, an environment variable, or an the keys file `~/.config/ptlos/api_keys.json` (never committed) — see `pyGTFSHandler/downloaders/utils/config.py`. See the [downloaders API reference](https://CityScope.github.io/pyGTFSHandler/api/pyGTFSHandler/downloaders/base/) for details, and [CONTRIBUTING.md](CONTRIBUTING.md) to add a new GTFS source.

## Tests

```bash
uv sync --extra dev
uv run pytest                       # fast, offline test suite
uv run pytest -m "not slow and not network"  # skip real-feed and live-API tests explicitly
```

## Documentation

- **[Examples](https://CityScope.github.io/pyGTFSHandler/examples/)** — a Cambridge, MA case study and the direction/headway methodology.
- **[API Reference](https://CityScope.github.io/pyGTFSHandler/api/)** — full class/method documentation.
- **[Methodology](https://CityScope.github.io/pyGTFSHandler/methodology/)** — the math behind calendar resolution, frequency expansion, and the headway algorithms.

To build the docs locally:

```bash
uv sync --extra docs
uv run mkdocs serve   # live-reloading dev server at http://127.0.0.1:8000
```

## Related project

[`UrbanAccessAnalyzer`](https://github.com/CityScope/UrbanAccessAnalyzer) builds on `pyGTFSHandler` to compute full accessibility indicators (isochrones, POI access, public-transport quality scores) from GTFS, OSM, and population data.

## License

[EUPL-1.2](LICENSE)

## Use as a library

pyGTFSHandler never writes into the current working directory. Its small on-disk cache (reverse-geocoding results)
lives in `pyGTFSHandler.cache.get_cache_dir(namespace, cache_dir=None)`: explicit argument, else
`<cache root>/pygtfshandler/<namespace>`, where the cache root is the one shared by all the packages (`geohierarchy.set_cache_root(path)`, else `$PTLOS_CACHE_DIR`, else `<tempdir>/ptlos-cache`). `pyGTFSHandler.cache.set_cache_dir(path)` or `$PYGTFSHANDLER_CACHE_DIR` moves only this package; a setting in the program beats the variables. Downloaders take explicit
output folders; API keys come from arguments, environment variables or the file named by `PYGTFSHANDLER_API_KEYS_FILE`.

```python
from geohierarchy import set_cache_root
set_cache_root("/data/my_project/cache")   # or: export PTLOS_CACHE_DIR=/data/my_project/cache
from pyGTFSHandler import Feed
```

## Large files

A pre-commit hook (`tools/check_large_files.py`, installed with `python3 tools/check_large_files.py --install`) refuses a commit with a file over 10 MB once: run the same commit again to keep it. Files over 49 MB are never committed.

## Local files

This repository is public. API keys (`api_keys.json`, `.env`), notes about a particular machine or its processes (hosting, uploads,
local paths) and upload scripts are never committed: keep notes as `*.local.md` or under `local/`, which `.gitignore` excludes.
