"""What the files of a feed say of its agencies and routes: own contacts, public or private source, and full length."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import polars as pl

from . import io

_SHARED = 3   # agencies that give one contact: it is that of the authority that publishes them
_PUBLIC = re.compile(r"\b(consorci\w*|autorita\w*|autorid\w*|authorit\w*|municipal\w*|ayuntamiento|ajuntament|concello|udal\w*|diputaci\w*|gobierno|govern|government|"
                     r"generalitat|xunta|junta|consell|cabildo|publi[ck]\w*|public transport|department|ministr\w*|county|council|borough|prefectur\w*|city of|transit district|verkehrsverbund|"
                     r"verkehrsbetriebe|metropolita\w*|regie|syndicat|gemeente|kommune)\b")
_COMPANY = re.compile(r"\b(s ?a ?u?|s ?l ?[ul]?|s ?coop|gmbh|ag|kg|inc|llc|ltd|limited|plc|corp|corporation|company|co|srl|spa|sas|sarl|bv|nv|ab|oy|as|aps|lda|ltda|pty|sro|doo|kk)$")
_STATE_SITE = re.compile(r"(^|\.)(gov|gob|gouv|gub|govt)(\.|$)")
_DIGITS = 7   # of a phone number: shorter ones are common services


def _text(folder: str | Path, name: str, columns: tuple[str, ...]) -> pl.LazyFrame | None:
    """The ``columns`` of a file as text (empty where missing)."""
    path = io.search_file(folder, name)
    if path is None:
        return None
    table = io.read_csv_lazy(path)
    there = table.collect_schema().names()
    return table.select((pl.col(c).cast(pl.Utf8).str.strip_chars().fill_null("") if c in there else pl.lit("")).alias(c) for c in columns)


def _contacts(folder: str | Path) -> dict[str, set]:
    """``{agency name: {phone, mail, site}}``."""
    table = _text(folder, "agency.txt", ("agency_name", "agency_url", "agency_phone", "agency_email"))
    found = defaultdict(set)
    for name, url, phone, mail in table.collect().iter_rows() if table is not None else ():
        digits = re.sub(r"\D", "", phone)
        site = re.sub(r"^(https?:/+)?(www\.)?", "", url.lower()).split("/")[0].strip()
        found[name] |= {digits[-9:] if len(digits) >= _DIGITS else "", mail.lower(), "" if site.startswith("example.") else site} - {""}
    return found


def own_contacts(folder: str | Path) -> dict[str, frozenset]:
    """Phone, mail and web site of every agency that no other agency of the feed gives.

    Args:
        folder: Unzipped feed.

    Returns:
        ``{agency name: contacts}``.
    """
    found = _contacts(folder)
    users = Counter(c for contacts in found.values() for c in contacts)
    return {name: frozenset(c for c in contacts if users[c] == 1) for name, contacts in found.items()}


def source_kinds(folder: str | Path) -> dict[str, str]:
    """Whether the data of each agency come from a public body or a private company.

    Public: words of the agency or publisher name, a government site, or a contact that several agencies share. Private: the legal form of a company in the name.

    Args:
        folder: Unzipped feed.

    Returns:
        ``{agency name: "public" or "private"}``, without the agencies the files say nothing of.
    """
    found = _contacts(folder)
    users = Counter(c for contacts in found.values() for c in contacts)
    info = _text(folder, "feed_info.txt", ("feed_publisher_name", "feed_publisher_url"))
    publisher = " ".join(v for row in (info.collect().rows() if info is not None else ()) for v in row)
    kinds = {}
    for name, contacts in found.items():
        if _is_public(publisher) or _is_public(name) or any(users[c] >= _SHARED or _STATE_SITE.search(c) for c in contacts):
            kinds[name] = "public"
        elif _COMPANY.search(re.sub(r"[^a-z0-9]+", " ", name.lower().replace(".", "")).strip()):
            kinds[name] = "private"
    return kinds


def _is_public(text: str) -> bool:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return bool(_PUBLIC.search(re.sub(r"[^a-z0-9]+", " ", plain)))


@lru_cache(maxsize=256)
def _extents(folder: str, _changed: float) -> dict[str, float]:
    stops = _text(folder, "stops.txt", ("stop_id", "stop_lat", "stop_lon"))
    trips = _text(folder, "trips.txt", ("trip_id", "route_id"))
    times = _text(folder, "stop_times.txt", ("trip_id", "stop_id"))
    if stops is None or trips is None or times is None:
        return {}
    lat, lon = pl.col("stop_lat").cast(pl.Float64, strict=False), pl.col("stop_lon").cast(pl.Float64, strict=False)
    box = times.join(trips, on="trip_id").select("route_id", "stop_id").unique().join(stops, on="stop_id").group_by("route_id").agg(
        (lat.max() - lat.min()).alias("y"), ((lon.max() - lon.min()) * lat.mean().radians().cos()).alias("x"))
    km = 111.2 * (pl.col("x") ** 2 + pl.col("y") ** 2).sqrt()
    return dict(box.select("route_id", km.fill_null(0.0)).collect().iter_rows())


def _seconds(column: str) -> pl.Expr:
    """Seconds of a ``HH:MM:SS`` text; hours can pass 24."""
    part = pl.col(column).str.split(":").list
    return sum(part.get(i, null_on_oob=True).cast(pl.Float64, strict=False) * s for i, s in enumerate((3600, 60, 1)))


def route_facts(folder: str | Path) -> pl.DataFrame:
    """Type, speed and stops of every route, also outside a loaded area.

    Args:
        folder: Unzipped feed.

    Returns:
        ``route_id``, ``route_type`` (GTFS code, null if missing), ``kmh`` (straight line from first to last stop, fastest trip; null if unknown), ``lon`` and ``lat`` (lists: its stops).
    """
    names = {"stops.txt": ("stop_id", "stop_lat", "stop_lon"), "trips.txt": ("trip_id", "route_id"), "routes.txt": ("route_id", "route_type"),
             "stop_times.txt": ("trip_id", "stop_id", "stop_sequence", "departure_time", "arrival_time")}
    stops, trips, routes, times = (_text(folder, name, columns) for name, columns in names.items())
    if any(t is None for t in (stops, trips, routes, times)):
        return pl.DataFrame(schema={"route_id": pl.Utf8, "route_type": pl.Int64, "kmh": pl.Float64, "lon": pl.List(pl.Float64), "lat": pl.List(pl.Float64)})
    stops = stops.select("stop_id", pl.col("stop_lat").cast(pl.Float64, strict=False).alias("lat"), pl.col("stop_lon").cast(pl.Float64, strict=False).alias("lon"))
    calls = times.join(trips, on="trip_id").join(stops, on="stop_id")
    order = pl.col("stop_sequence").cast(pl.Float64, strict=False)
    ends = calls.group_by("route_id", "trip_id").agg(pl.col("lat", "lon").sort_by(order).first().name.suffix("_a"), pl.col("lat", "lon").sort_by(order).last().name.suffix("_b"),
                                                     _seconds("departure_time").sort_by(order).first().alias("leaves"), _seconds("arrival_time").sort_by(order).last().alias("arrives"))
    x = (pl.col("lon_b") - pl.col("lon_a")) * ((pl.col("lat_a") + pl.col("lat_b")) / 2).radians().cos()
    km, hours = 111.2 * (x ** 2 + (pl.col("lat_b") - pl.col("lat_a")) ** 2).sqrt(), (pl.col("arrives") - pl.col("leaves")) / 3600
    speed = ends.group_by("route_id").agg(pl.when(hours > 0).then(km / hours).max().alias("kmh"))
    places = calls.select("route_id", "lon", "lat").drop_nulls().unique().sort("route_id", "lon", "lat").group_by("route_id").agg("lon", "lat")
    kinds = routes.select("route_id", pl.col("route_type").cast(pl.Int64, strict=False)).unique("route_id")
    return kinds.join(speed, on="route_id").join(places, on="route_id").sort("route_id").collect()


def route_extents(folder: str | Path) -> dict[str, float]:
    """Diagonal of the box around all stops of every route, also those outside a loaded area.

    Args:
        folder: Unzipped feed.

    Returns:
        ``{route_id: km}``.
    """
    path = io.search_file(folder, "stop_times.txt")
    return {} if path is None else _extents(str(folder), Path(path).stat().st_mtime)
