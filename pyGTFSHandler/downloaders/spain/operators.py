# -*- coding: utf-8 -*-
"""Operator, authority and levels of the routes of Spanish feeds.

Per route (``describe_feed``):

* ``operator``: the company running it (the route's agency).
* ``authority``: the public body managing it.
* ``authority_level``: ``local`` (one municipality), ``regional`` (several, up to the autonomous community),
  ``national`` or ``private`` (commercial, no managing authority).
* ``route_level``, from the stops of one trip per ``shape_id``: ``local`` (over 75 % of stops in one
  municipality), ``interregional`` (at least 25 % outside its main autonomous community), else ``regional``.
  Empty without a readable trip; `with_feed_route_level` fills it with the feed's commonest level.
* ``basis``: how the authority was found: ``operator`` (rules table), ``keyword`` (words such as Ayuntamiento
  or Consorcio), ``url`` (agency domain), ``feed`` (the feed's other routes) or ``geography`` (the community's
  authority, or none).

``describe_feeds`` lists the unique values per feed. Spain-specific knowledge is only in
``data/authority_rules.csv`` (first match wins; level ``route`` follows the route level, interregional
meaning national) and ``data/provinces.csv``. Municipalities are GISCO LAU 2021 (`load_municipalities`,
downloaded once) or your ``municipalities`` (``GEOID`` = INE code, ``geometry``).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Union

import pandas as pd

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    import geopandas as gpd
    import polars as pl

DATA = Path(__file__).parent / "data"
RULES_FILE = DATA / "authority_rules.csv"
PROVINCES_FILE = DATA / "provinces.csv"
LAU_URL = "https://gisco-services.ec.europa.eu/distribution/v2/lau/download/ref-lau-2021-01m.geojson.zip"
LAU_MEMBER = "LAU_RG_01M_2021_4326.geojson"
AUTHORITY_LEVELS = ("local", "regional", "national", "private")
ROUTE_LEVELS = ("local", "regional", "interregional")
LOCAL_SHARE, OTHER_REGION_SHARE = 0.75, 0.25
_NATIONAL_NAME = ("renfe", "adif", "aena", "aecfa", "vac-", "vac_", "concesion estatal", "estatal", "ministerio")
_FROM_ROUTE = {"interregional": "national", "regional": "regional", "local": "local"}

Source = Union[str, Path]


def load_rules(path: Optional[Source] = None) -> pd.DataFrame:
    """The authority rules (``pattern``, ``authority``, ``authority_level``, ``kind``, ``note``); the packaged table by default."""
    return pd.read_csv(path or RULES_FILE, dtype=str).fillna("")


def load_provinces() -> pd.DataFrame:
    """Province code -> province, autonomous community and the community's transport authority."""
    return pd.read_csv(PROVINCES_FILE, dtype=str)


def load_municipalities(cache_dir: Optional[Source] = None) -> gpd.GeoDataFrame:
    """Every Spanish municipality (``GEOID`` 5-digit INE code, ``name``, ``geometry``, EPSG:4326) from the GISCO LAU 2021 boundaries.

    Downloaded once (the whole-Europe zip, about 106 MB) into ``cache_dir`` (default ``~/.cache/pyGTFSHandler``) and kept there as a small parquet."""
    import geopandas as gpd
    import requests

    cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "pyGTFSHandler"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "es_municipalities_lau2021.parquet"
    if out.exists():
        return gpd.read_parquet(out)
    zp = cache / "ref-lau-2021-01m.geojson.zip"
    if not zp.exists():
        r = requests.get(LAU_URL, stream=True, timeout=300)
        r.raise_for_status()
        with open(zp.with_suffix(".part"), "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        zp.with_suffix(".part").rename(zp)
    with zipfile.ZipFile(zp) as z:
        z.extract(LAU_MEMBER, cache)
    g = gpd.read_file(cache / LAU_MEMBER, where="CNTR_CODE='ES'", engine="pyogrio")
    (cache / LAU_MEMBER).unlink()
    g = g.rename(columns={"LAU_ID": "GEOID", "LAU_NAME": "name"})[["GEOID", "name", "geometry"]]
    g["GEOID"] = g["GEOID"].astype(str).str.zfill(5)
    g = g.to_crs(4326)
    g.to_parquet(out)
    return g


class _Feed:
    """Read GTFS tables from a ``.zip`` or from an unzipped folder."""

    def __init__(self, source: Source) -> None:
        self.path = Path(source)
        self._zip = zipfile.ZipFile(self.path) if self.path.is_file() else None
        self._names = {n.lower().rsplit("/", 1)[-1]: n for n in self._zip.namelist()} if self._zip else {}

    def has(self, table: str) -> bool:
        return table in self._names if self._zip else (self.path / table).exists()

    def read(self, table: str) -> bytes:
        return self._zip.read(self._names[table]) if self._zip else (self.path / table).read_bytes()

    def close(self) -> None:
        if self._zip:
            self._zip.close()


def _table(feed: _Feed, name: str) -> pd.DataFrame:
    if not feed.has(name):
        return pd.DataFrame()
    d = pd.read_csv(io.BytesIO(feed.read(name)), dtype=str, encoding="utf-8-sig", on_bad_lines="skip", skipinitialspace=True).fillna("")
    d.columns = [c.strip() for c in d.columns]
    return d.apply(lambda c: c.str.strip())


def _pl_table(feed: _Feed, name: str, columns: List[str]):
    """Selected columns of a (possibly large) table as a polars frame, as strings; header names are stripped of spaces."""
    import polars as pl

    raw = feed.read(name)
    head = raw[: raw.index(b"\n")].decode("utf-8-sig", "replace").rstrip("\r").split(",")
    idx = [[h.strip().strip('"') for h in head].index(c) for c in columns]
    d = pl.read_csv(io.BytesIO(raw), columns=sorted(idx),   # file order on polars 1 and 2
                    infer_schema_length=0, truncate_ragged_lines=True)
    return d.rename(dict(zip(d.columns, [c for _, c in sorted(zip(idx, columns))]))).select(columns)


def routes_agencies(feed: _Feed) -> pd.DataFrame:
    """One row per route: ``route_id``, ``route_short_name``, ``route_type``, ``agency_id`` and ``operator`` (name of the route's agency)."""
    routes, agency = _table(feed, "routes.txt"), _table(feed, "agency.txt")
    cols = ["route_id", "route_short_name", "route_type", "agency_id", "operator"]
    if routes.empty:
        return pd.DataFrame(columns=cols)
    first = agency["agency_name"].iloc[0] if len(agency) and "agency_name" in agency else ""
    first_id = agency["agency_id"].iloc[0] if len(agency) and "agency_id" in agency else ""
    out = routes[[c for c in ("route_id", "route_short_name", "route_type", "agency_id") if c in routes.columns]].copy()
    out["agency_id"] = out["agency_id"].replace("", first_id) if "agency_id" in out else first_id
    if "agency_id" in agency and "agency_name" in agency:
        out = out.merge(agency[["agency_id", "agency_name"]].rename(columns={"agency_name": "operator"}), on="agency_id", how="left")
    else:
        out["operator"] = first
    out["operator"] = out["operator"].fillna(first)
    for c in cols:
        if c not in out:
            out[c] = ""
    return out[cols]


def _stop_places(feed: _Feed, municipalities) -> pd.DataFrame:
    """``stop_id`` -> ``municipality`` (INE code), ``province`` and ``community`` (stops outside Spain get a pseudo-municipality per 0.1 degree cell and the community ``Outside Spain``)."""
    import geopandas as gpd

    s = _table(feed, "stops.txt")
    if s.empty or "stop_lon" not in s:
        return pd.DataFrame(columns=["stop_id", "municipality", "province", "community"])
    s["stop_id"] = s["stop_id"].str.strip()
    s["lon"], s["lat"] = pd.to_numeric(s["stop_lon"], errors="coerce"), pd.to_numeric(s["stop_lat"], errors="coerce")
    s = s.dropna(subset=["lon", "lat"])
    pts = gpd.GeoDataFrame(s[["stop_id"]].reset_index(drop=True), geometry=gpd.points_from_xy(s["lon"], s["lat"]), crs=4326)
    j = gpd.sjoin(pts, municipalities[["GEOID", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    miss = j["GEOID"].isna()
    if miss.any():                                  # coastal / simplified-boundary misses: the nearest municipality within about 1 km
        near = gpd.sjoin_nearest(pts[miss.to_numpy()].to_crs(3035), municipalities[["GEOID", "geometry"]].to_crs(3035), how="left", max_distance=1000)
        near = near[~near.index.duplicated()]
        j.loc[near.index, "GEOID"] = near["GEOID"]
    prov = load_provinces().set_index("province_code")["community"]
    out = pd.DataFrame({"stop_id": j["stop_id"].to_numpy(), "municipality": j["GEOID"].to_numpy(), "lon": s["lon"].to_numpy()[j.index], "lat": s["lat"].to_numpy()[j.index]})
    out["province"] = out["municipality"].str[:2]
    out["community"] = out["province"].map(prov)
    # stops outside Spain (cross-border lines, e.g. into France or Portugal): a pseudo-municipality per 0.1 degree cell (about 10 km) and the community "Outside Spain"
    abroad = out["municipality"].isna()
    out.loc[abroad, "municipality"] = "x_" + out.loc[abroad, "lon"].round(1).astype(str) + "_" + out.loc[abroad, "lat"].round(1).astype(str)
    out.loc[abroad, ["province", "community"]] = ["99", "Outside Spain"]
    return out.drop(columns=["lon", "lat"])


def trip_shapes(feed: _Feed) -> pl.DataFrame:
    """``trip_id`` -> ``route_id`` and ``shape_id`` for every trip (polars frame).

    The feed's own ``shape_id`` is kept; trips without one get a generated id, ``gen_<hash>``, shared by the trips of the same route that call at the same
    stops in the same order. Trips without stop times are left out."""
    import polars as pl

    shapes = any(c.strip() == "shape_id" for c in feed.read("trips.txt").split(b"\n", 1)[0].decode("utf-8-sig", "replace").split(","))
    trips = _pl_table(feed, "trips.txt", ["route_id", "trip_id"] + (["shape_id"] if shapes else [])).with_columns(pl.all().str.strip_chars())
    if not shapes:
        trips = trips.with_columns(pl.lit("").alias("shape_id"))
    st = (_pl_table(feed, "stop_times.txt", ["trip_id", "stop_id", "stop_sequence"]).with_columns(pl.all().str.strip_chars())
          .with_columns(pl.col("stop_sequence").cast(pl.Int64, strict=False)).sort("trip_id", "stop_sequence")
          .group_by("trip_id", maintain_order=True).agg(pl.col("stop_id").str.join("|").alias("pattern")))
    out = trips.join(st, on="trip_id", how="inner").with_columns(
        pl.when(pl.col("shape_id") != "").then(pl.col("shape_id")).otherwise(pl.concat_str([pl.lit("gen_"), pl.col("pattern").hash().cast(pl.Utf8)])).alias("shape_id"))
    return out.select("route_id", "trip_id", "shape_id", "pattern")


def route_levels(feed: _Feed, municipalities: gpd.GeoDataFrame) -> pd.DataFrame:
    """Per route: ``route_level`` (see module doc), ``n_stops``, ``main_municipality``, ``main_community``, ``other_community_share``, ``shape_ids`` and ``n_shapes``.

    The stops are those of one trip per shape of the route (shapes the feed lacks are generated, see `trip_shapes`). Routes without a readable trip are missing from the result."""
    cols = ["route_id", "route_level", "n_stops", "main_municipality", "main_community", "other_community_share", "spain_share", "shape_ids", "n_shapes"]
    if not all(feed.has(t) for t in ("trips.txt", "stop_times.txt", "stops.txt")):
        return pd.DataFrame(columns=cols)
    try:
        ts = trip_shapes(feed)
        one = ts.unique(subset=["route_id", "shape_id"], keep="first", maintain_order=True)
        stop_times = _pl_table(feed, "stop_times.txt", ["trip_id", "stop_id"])
    except Exception:
        return pd.DataFrame(columns=cols)
    import polars as pl

    one_pd = one.select("route_id", "trip_id", "shape_id").to_pandas()
    st = stop_times.with_columns(pl.all().str.strip_chars()).filter(pl.col("trip_id").is_in(list(one_pd["trip_id"]))).unique().to_pandas()
    places = _stop_places(feed, municipalities)
    pts = one_pd.merge(st, on="trip_id").drop_duplicates(["route_id", "stop_id"]).merge(places, on="stop_id", how="inner")
    names = one_pd.groupby("route_id")["shape_id"].agg(lambda x: "; ".join(x))
    out = []
    for rid, g in pts.groupby("route_id"):
        n = len(g)
        mun, com = g["municipality"].value_counts(), g["community"].value_counts()
        other = 1 - com.iloc[0] / n
        level = "local" if mun.iloc[0] / n > LOCAL_SHARE else "interregional" if other >= OTHER_REGION_SHARE else "regional"
        out.append({"route_id": rid, "route_level": level, "n_stops": n, "main_municipality": mun.index[0], "main_community": com.index[0],
                    "other_community_share": round(float(other), 3), "spain_share": round(float((g["community"] != "Outside Spain").mean()), 3), "shape_ids": names[rid], "n_shapes": names[rid].count(";") + 1})
    return pd.DataFrame(out, columns=cols)


def authority_of(text: str, rules: pd.DataFrame, who: str = "", url: str = "", operator: str = "") -> Optional[Tuple[str, str, str]]:
    """``(authority, authority_level, basis)`` from the first rule matching: the route's own ``operator`` is tried first, then ``text`` (feed name | publisher | operator).

    Rules of kind ``keyword`` can name ``who`` (publisher or operator); kind ``url`` rules also look at ``url``. ``None`` when nothing matches."""
    kinds = list(rules["kind"]) if "kind" in rules else ["operator"] * len(rules)
    for t in (operator.lower(), text.lower()):
        if not t:
            continue
        for pattern, authority, level, kind in zip(rules["pattern"], rules["authority"], rules["authority_level"], kinds):
            if re.search(pattern, t + (" | " + url.lower() if kind == "url" else "")):
                return authority.replace("{who}", who or "not named"), level, kind
    return None


def _feed_scope(places: pd.DataFrame, text: str) -> str:
    """Authority level suggested by a whole feed's stops: ``national`` for state names or three communities, ``local`` when 75 % of the stops are in one municipality, else ``regional``."""
    if any(w in text.lower() for w in _NATIONAL_NAME):
        return "national"
    if places.empty:
        return "regional"
    com = places["community"].value_counts(normalize=True)
    if (com >= OTHER_REGION_SHARE).sum() >= 3:
        return "national"
    return "local" if places["municipality"].value_counts(normalize=True).iloc[0] > LOCAL_SHARE else "regional"


def _stops_lonlat(feed: _Feed):
    import numpy as np

    d = _table(feed, "stops.txt")
    if d.empty or "stop_lon" not in d:
        return np.array([]), np.array([])
    lon, lat = pd.to_numeric(d["stop_lon"], errors="coerce"), pd.to_numeric(d["stop_lat"], errors="coerce")
    ok = lon.notna() & lat.notna()
    return lon[ok].to_numpy(), lat[ok].to_numpy()


def _unique(values) -> str:
    return "; ".join(dict.fromkeys(v for v in values if v))


def describe_feed(source: Source, name: str = "", publisher: str = "", municipalities: gpd.GeoDataFrame | None = None, rules: Optional[pd.DataFrame] = None,
                  defaults: Optional[dict] = None, drop_foreign: bool = True) -> Tuple[dict, pd.DataFrame]:
    """Route and feed metadata of one feed (a ``.zip`` or an unzipped folder).

    Args:
        source: the feed.
        name: the catalogue's name of the feed (takes part in the rule matching).
        publisher: its publishing organisation (same use).
        municipalities: GeoDataFrame (``GEOID``, ``geometry``); `load_municipalities()` by default.
        rules: authority rules (`load_rules()` by default).
        defaults: known facts about the feed when the rules find nothing for a route: ``{"authority": ..., "authority_level": ...}``.
        drop_foreign: leave out the routes whose stops are all outside Spain (default).

    Returns:
        ``(feed, routes)``. ``routes`` has one row per route: ``route_id``, ``route_short_name``, ``route_type``, ``agency_id``, ``operator``,
        ``authority``, ``authority_level``, ``route_level``, ``basis``, ``n_stops``, ``main_municipality``, ``main_community``, ``other_community_share``, ``shape_ids``, ``n_shapes``.
        ``feed`` has the unique ``operators``, ``authorities``, ``authority_levels`` and ``route_levels`` (``"; "`` joined), ``region`` (community of most stops),
        ``n_routes`` and ``needs_review`` (most routes classified by ``geography`` only).
    """
    rules = load_rules() if rules is None else rules
    municipalities = load_municipalities() if municipalities is None else municipalities
    prov = load_provinces().set_index("province_code")
    f = _Feed(source)
    try:
        places = _stop_places(f, municipalities)
        agency = _table(f, "agency.txt")
        names = [n.strip() for n in agency["agency_name"]] if "agency_name" in agency else []
        url = " ".join(agency["agency_url"]) if "agency_url" in agency else ""
        routes = routes_agencies(f).merge(route_levels(f, municipalities), on="route_id", how="left")
        if drop_foreign:
            routes = routes[routes["spain_share"].isna() | (routes["spain_share"] > 0)].reset_index(drop=True)
        region = places["community"].value_counts().index[0] if len(places) else ""
        region_authority = prov["community_authority"].get(places["province"].value_counts().index[0], "") if len(places) else ""
        scope = _feed_scope(places, " ".join([name, publisher] + names))
    finally:
        f.close()
    found = [authority_of(f"{name} | {publisher} | {o}", rules, publisher or o, url, o) for o in routes["operator"]]
    routes["basis"] = [x[2] if x else "" for x in found]
    routes["authority"] = [x[0] if x else "" for x in found]
    routes["authority_level"] = [x[1] if x else "" for x in found]
    known = routes[routes["basis"] != ""]
    # feed default: what the feed's own rule-matched routes agree on (same publisher), else the given defaults, else geography
    feed_auth = (known["authority"].mode().iloc[0], known["authority_level"].mode().iloc[0]) if len(known) and known["authority"].nunique() == 1 else None
    for i in routes.index[routes["basis"] == ""]:
        if feed_auth:
            routes.loc[i, ["authority", "authority_level", "basis"]] = [*feed_auth, "feed"]
        elif defaults:
            routes.loc[i, ["authority", "authority_level", "basis"]] = [defaults["authority"], defaults["authority_level"], "feed"]
        else:
            lv = scope if scope != "local" else "local"
            routes.loc[i, ["authority", "authority_level", "basis"]] = [
                (f"{region_authority} (assumed from location)" if lv == "regional" and region_authority else "not identified"), lv, "geography"]
    routes["route_level"] = routes["route_level"].fillna("")        # routes without a readable trip stay empty: see `with_feed_route_level`
    routes["n_shapes"] = routes["n_shapes"].fillna(0).astype(int)
    routes["shape_ids"] = [v if isinstance(v, str) and v else f"gen_route_{r}" for v, r in zip(routes["shape_ids"], routes["route_id"])]   # no trip: one placeholder shape
    state = (routes["basis"] == "geography") & (routes["route_level"] == "interregional")   # a line between communities with no other information: state concession
    routes.loc[state, ["authority", "authority_level"]] = ["Ministerio de Transportes (state concession, inferred from the route)", "national"]
    routes["authority_level"] = [_FROM_ROUTE.get(rl, "regional") if al == "route" else al for al, rl in zip(routes["authority_level"], routes["route_level"])]
    feed = {
        "operators": _unique(routes["operator"]),
        "authorities": _unique(routes["authority"]),
        "authority_levels": _unique(l for l in AUTHORITY_LEVELS if l in set(routes["authority_level"])),
        "route_levels": _unique(l for l in ROUTE_LEVELS if l in set(routes["route_level"])),
        "region": region,
        "n_routes": len(routes),
        "needs_review": bool(len(routes) and (routes["basis"] == "geography").mean() > 0.5),
    }
    return feed, routes


def describe_feeds(feeds: Iterable[dict], municipalities: gpd.GeoDataFrame | None = None, rules: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """`describe_feed` for many feeds. Each item is a dict with ``feed_id``, ``path`` and optionally ``name``, ``publisher`` and ``defaults``. Returns the feed table and the route table (with ``feed_id``)."""
    rows: List[dict] = []
    parts: List[pd.DataFrame] = []
    rules = load_rules() if rules is None else rules
    municipalities = load_municipalities() if municipalities is None else municipalities
    for item in feeds:
        feed, routes = describe_feed(item["path"], item.get("name", ""), item.get("publisher", ""), municipalities, rules, item.get("defaults"))
        rows.append({"feed_id": item["feed_id"], "name": item.get("name", ""), "publisher": item.get("publisher", ""), **feed})
        routes.insert(0, "feed_id", item["feed_id"])
        parts.append(routes)
    return pd.DataFrame(rows), (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())


def with_feed_route_level(routes: pd.DataFrame, default: str = "regional") -> pd.DataFrame:
    """Copy of a route table (`describe_feeds`) where routes with an empty ``route_level`` take the most common level of the routes of their feed (``feed_id`` column; the whole table without it), else ``default``."""
    out = routes.copy()
    key = out["feed_id"] if "feed_id" in out else pd.Series(0, index=out.index)
    known = out["route_level"] != ""
    modal = out[known].groupby(key[known])["route_level"].agg(lambda x: x.mode().iloc[0])
    out["route_level"] = [lv if lv else modal.get(k, default) for lv, k in zip(out["route_level"], key)]
    return out
