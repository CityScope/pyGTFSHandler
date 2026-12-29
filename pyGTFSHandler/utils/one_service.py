"""Which agencies of different feeds publish one service, and which are companies that compete on the same stops.

Two agencies that share stop patterns are **one** service when any of these holds:

- two names give the same phone, mail or web site, which no other agency of either feed gives;
- their timetables meet on ``MET`` of the departures (``utils.departures``): two vehicles are not at the same stops in the same minute;
- the lines have the same number on at least ``LINES`` of the trips;
- the agency has the same name and the lines have the same name, or no name.

Without such proof, a route both run whole is still one service: most are, and one of the timetables can be out of date. Competitors have to be clear, pattern by
pattern and by the full length of the route:

- up to ``LOCAL_KM``: never;
- up to ``NATIONAL_KM``: both sources known to be private, both agency ids given and different, and other travel times;
- longer: not two public sources, and other route ids or, where the ids say nothing, other travel times.

In both cases no departure meets, nothing is in common in names, line numbers, contacts and ids, and the law of the country, where given, allows competitors on
routes of both.

Routes that only share a part (one is inside the other) are not compared without proof: they are other lines.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

import polars as pl

from .departures import PAIR, departures_met

MET = 0.5
LINES = 0.5
LOCAL_KM = 50.0
NATIONAL_KM = 100.0
_ID = 3   # characters of an id that says something: "1" is in every feed
_COMMON = {"bus", "buses", "autobus", "autobuses", "autocares", "transportes", "transports", "transport", "coach", "coaches", "lines", "rail", "de", "la", "el", "the", "of", "and", "y"}
_LEGAL = {"s", "a", "l", "u", "sa", "sl", "slu", "sau", "sal", "sll", "inc", "llc", "ltd", "gmbh", "ag", "co", "corp"}


def agency_key(name: str | None) -> str:
    """Agency name without accents, punctuation and legal forms."""
    text = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode().lower()
    return " ".join(w for w in re.findall(r"[a-z0-9]+", text) if w not in _LEGAL)


def line_numbers(name: str | None) -> set[str]:
    """What identifies a line in its name: its numbers of two digits or more, else its words with a digit."""
    words = re.findall(r"[a-z0-9]+", (name or "").lower())
    numbers = {n.lstrip("0") for w in words for n in re.findall(r"\d{2,}", w)} - {""}
    return numbers or {w for w in words if any(c.isdigit() for c in w)}


def _line_names(trips: pl.DataFrame) -> pl.DataFrame:
    """Per pair of agencies, the share of trips on patterns where both use the same line number (``lines``), and the same name or none (``names``)."""
    part = trips.group_by("stop_pattern_id", "file_id", "agency").agg(pl.len().alias("runs"), pl.col("line").unique())
    texts = pl.List(pl.Utf8)
    part = part.with_columns(
        pl.col("line").map_elements(lambda names: sorted(set().union(*map(line_numbers, names))), return_dtype=texts).alias("number"),
        pl.col("line").map_elements(lambda names: sorted({(n or "").strip().lower() for n in names}), return_dtype=texts).alias("name"))
    other = part.select("stop_pattern_id", other_file="file_id", other_agency="agency", other_number="number", other_name="name")
    pairs = part.join(other, on="stop_pattern_id").filter(pl.col("file_id") != pl.col("other_file"))
    number = pl.col("number").list.set_intersection("other_number").list.len() > 0
    name = (pl.col("name").list.set_intersection("other_name").list.len() > 0) | (pl.col("name") == [""]) | (pl.col("other_name") == [""])
    runs = pl.col("runs")
    return pairs.group_by(PAIR).agg(((number * runs).sum() / runs.sum()).alias("lines"), ((name * runs).sum() / runs.sum()).alias("names"))


def _names_alike(a: str, b: str) -> bool:
    """Whether two agency names share a word that is not common to many."""
    return bool(set(agency_key(a).split()) & set(agency_key(b).split()) - _COMMON)


def _ids(trips: pl.DataFrame, column: str) -> dict[tuple, set]:
    """``{(file, agency): ids}`` of a column, in lower case."""
    out: dict = defaultdict(set)
    for file, agency, value in trips.select("file_id", "agency", column).unique().iter_rows():
        out[(file, agency)] |= {value.lower()} if value else set()
    return out


def compare_agencies(trips: pl.DataFrame, routes: pl.DataFrame, near: dict[str, list], same: float, known: dict[tuple[str, str], bool] | None = None,
                     contacts: dict[tuple, frozenset] | None = None, kinds: dict[tuple, str] | None = None) -> pl.DataFrame:
    """The pairs of agencies of different feeds with a common stop pattern, and whether they publish one service.

    Args:
        trips: ``stop_pattern_id``, ``file_id``, ``agency``, ``line``, ``agency_ref`` and ``route_ref`` (their ids), one row per trip.
        routes: See ``departures.departures_met``.
        near: ``{station: stations taken as the same one}``.
        same: Part of the stations of both routes that makes them one.
        known: ``{(agency, agency): one service or not}``, where the user knows; before any other evidence.
        contacts: ``{(file_id, agency): own contacts}`` (``feed_metadata.own_contacts``).
        kinds: ``{(file_id, agency): "public" or "private"}`` where known (``feed_metadata.source_kinds``).

    Returns:
        ``file_id``, ``agency``, ``other_file``, ``other_agency`` (both ways), the evidence (``met``, ``n_routes``, ``lines``, ``names``,
        ``contact``, ``kinds`` of both sources), ``one`` (proved), ``patterns`` (where they are taken as one service without proof)
        and ``competing`` (patterns where they compete).
    """
    contacts, kinds = contacts or {}, kinds or {}
    out = _line_names(trips).join(departures_met(routes, near, same), on=PAIR, how="left").with_columns(pl.col("met", "n_routes").fill_null(0)).sort(PAIR)
    said = {frozenset(map(agency_key, names)): v for names, v in (known or {}).items()}
    agency_ids, route_ids, rows, proof = _ids(trips, "agency_ref"), _ids(trips, "route_ref"), [], {}
    for r in out.iter_rows(named=True):
        a, b = (r["file_id"], r["agency"]), (r["other_file"], r["other_agency"])
        same_name = agency_key(a[1]) == agency_key(b[1])
        contact = bool(contacts.get(a, frozenset()) & contacts.get(b, frozenset()))
        proof[(a, b)] = contact and not same_name or r["met"] >= MET or r["lines"] >= LINES or same_name and r["names"] >= LINES
        shared = agency_ids[a] & agency_ids[b], route_ids[a] & route_ids[b]
        unlike = r["met"] == 0 and not (contact or r["lines"] > 0 or _names_alike(a[1], b[1]) or any(len(i) >= _ID for s in shared for i in s))
        known = {"kinds": [kinds.get(a, ""), kinds.get(b, "")], "other_agency_id": bool(agency_ids[a] and agency_ids[b]) and not shared[0], "other_route_ids": bool(route_ids[a] and route_ids[b]) and not shared[1]}
        rows.append((a, b, contact, known, unlike, r))
    result = []
    for a, b, contact, known_of, unlike, r in rows:
        told = said.get(frozenset((agency_key(a[1]), agency_key(b[1]))))
        one = told if told is not None else proof[(a, b)] or proof.get((b, a), False)
        compete = [w["pattern"] for w in r["whole"] or [] if told is False or told is None and not one and unlike and _competes(w, **known_of)]
        usual = [] if one else [w["pattern"] for w in r["whole"] or [] if w["pattern"] not in compete]
        result.append((contact, known_of["kinds"], one, sorted(usual), sorted(compete)))
    schema = {"contact": pl.Boolean, "kinds": pl.List(pl.Utf8), "one": pl.Boolean, "patterns": pl.List(pl.Utf8), "competing": pl.List(pl.Utf8)}
    return pl.concat([out.drop("whole"), pl.DataFrame(result, schema=schema, orient="row")], how="horizontal")


def _competes(route: dict, kinds: list[str], other_agency_id: bool, other_route_ids: bool) -> bool:
    """Whether two agencies with nothing in common but the stops compete on a route.

    Args:
        route: ``km``, ``other_pace`` and ``allowed`` of the route (``departures.departures_met``).
        kinds: Of both sources: "public", "private" or empty if unknown.
        other_agency_id: Both have an agency id, and they differ.
        other_route_ids: Both have route ids, and none is the same.
    """
    if not route["allowed"]:
        return False
    if route["km"] > NATIONAL_KM:
        return kinds != ["public", "public"] and (other_route_ids or route["other_pace"])
    return route["km"] > LOCAL_KM and kinds == ["private", "private"] and other_agency_id and route["other_pace"]


def service_groups(trips: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """The agencies of each pattern joined into services by the ``pairs``.

    Args:
        trips: ``stop_pattern_id``, ``file_id``, ``agency``.
        pairs: Result of :func:`compare_agencies`.

    Returns:
        ``stop_pattern_id``, ``file_id``, ``agency``, ``service`` (number within the pattern).
    """
    linked = set(pairs.filter("one").select(PAIR).iter_rows())
    local = {(pattern, *pair) for *pair, patterns in pairs.select(*PAIR, "patterns").iter_rows() for pattern in patterns}
    rows = []
    for (pattern,), part in trips.select("stop_pattern_id", "file_id", "agency").unique().sort("stop_pattern_id", "file_id", "agency").group_by("stop_pattern_id", maintain_order=True):
        groups: list[list[tuple]] = []
        for node in part.select("file_id", "agency").iter_rows():
            near = [g for g in groups if any((*node, *m) in linked or (pattern, *node, *m) in local for m in g)]
            groups = [g for g in groups if g not in near] + [[node, *(m for g in near for m in g)]]
        rows += [(pattern, *node, i) for i, g in enumerate(groups) for node in g]
    return pl.DataFrame(rows, schema={"stop_pattern_id": pl.Utf8, "file_id": trips.schema["file_id"], "agency": pl.Utf8, "service": pl.Int64}, orient="row")
