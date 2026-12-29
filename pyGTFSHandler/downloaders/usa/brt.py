# -*- coding: utf-8 -*-
"""Mark Bus Rapid Transit routes in downloaded NTD feeds.

GTFS has no BRT ``route_type`` (neither basic nor extended; 702 is express bus), so agencies publish
``route_type=3``. For feeds NTD marks as BRT, the downloaded copy gets ``BRT_ROUTE_TYPE``, a value neither
scheme uses:

1. BRT is the feed's only NTD bus mode and all routes share one ``route_type``: every route is changed.
2. Otherwise (BRT and plain bus in one feed): only the routes listed in ``KNOWN_BRT_ROUTES``, checked
   against the agencies' data, are changed; the rest are logged for manual review.
"""

import logging
from pathlib import Path
from typing import Dict, List, Set, Union

import polars as pl

logger = logging.getLogger(__name__)

#: NTD modes that, like BRT, ordinarily encode as route_type=3 (Bus) --
#: if any of these coexist with "Bus Rapid Transit" against the same feed
#: URL, the feed mixes BRT with plain bus service and case 1 (blanket
#: unique-route_type overwrite) is unsafe.
_OTHER_BUS_FAMILY_MODES = {"Bus", "Commuter Bus", "Trolleybus"}

#: route_type written for BRT in the downloaded copies only. 702 is the GTFS
#: extended code "Express Bus Service", the closest one other tools understand;
#: consumers of these files must not read it literally as express bus.
BRT_ROUTE_TYPE = 702

#: Verified (not memory-guessed) route_short_name/route_id values for
#: agencies whose BRT lines share a feed with non-BRT service at a
#: non-unique route_type, keyed by NTD agency id. Each value is the set
#: of `route_short_name` OR `route_id` strings (matched against both
#: columns) that are that agency's actual BRT line(s) in their published
#: GTFS. Extend this table only with entries checked against a real
#: source (the feed itself, transit.land, or a citable secondary source
#: quoting the feed) -- see `brt.py`'s module docstring.
#:
#: Sources (agency route pages, transit.land; NTD ids from the NTD `ntd_id` field):
#: - GCRTA (Cleveland), NTD 50015: HealthLine "HL" (https://www.transit.land/routes/r-dpmu-hl)
#: - ABQ RIDE (Albuquerque), NTD 60019: ART Red Line "766"
#: - LA Metro, NTD 90154: G Line "901", J Line "910"/"950"
#: Still unverified (real BRT lines, but no citable GTFS field value
#: found via web search -- needs a direct feed pull, not search snippets):
#: Pittsburgh PRT East/West Busway, Eugene LTD EmX, Kansas City RideKC
#: MAX, Richmond GRTC Pulse, Minneapolis METRO A/C/D.
KNOWN_BRT_ROUTES: Dict[str, Set[str]] = {
    "50015": {"HL"},
    "60019": {"766"},
    "90154": {"901", "910", "950"},
}


def _load_routes(routes_path: Path) -> pl.DataFrame:
    return pl.read_csv(routes_path, infer_schema_length=None)


def resolve_and_apply_brt(
    gtfs_dir: Union[str, Path], ntd_id: str, feed_ntd_modes: Set[str]
) -> Dict[str, object]:
    """Set the ``route_type`` of BRT routes in an extracted feed, rewriting ``routes.txt``.

    Args:
        gtfs_dir: Feed folder.
        ntd_id: NTD agency id, used to look up known BRT routes.
        feed_ntd_modes: All NTD mode names sharing this feed.

    Returns:
        ``{"overwritten": rows changed, "matched_by": "unique_route_type" | "known_routes" | "none"}``.
    """
    routes_path = Path(gtfs_dir) / "routes.txt"
    if not routes_path.is_file():
        logger.warning(f"No routes.txt in '{gtfs_dir}'; cannot apply BRT override.")
        return {"overwritten": 0, "matched_by": "none"}

    routes = _load_routes(routes_path)
    unique_types = routes["route_type"].unique().to_list()
    mixes_with_plain_bus = bool(feed_ntd_modes & _OTHER_BUS_FAMILY_MODES)

    if len(unique_types) == 1 and not mixes_with_plain_bus:
        routes = routes.with_columns(pl.lit(BRT_ROUTE_TYPE).alias("route_type"))
        routes.write_csv(routes_path)
        logger.info(
            f"NTD BRT feed '{ntd_id}': single route_type ({unique_types[0]}), BRT is the "
            f"feed's only bus-family mode -- overwrote all {routes.height} routes to "
            f"BRT_ROUTE_TYPE={BRT_ROUTE_TYPE}."
        )
        return {"overwritten": routes.height, "matched_by": "unique_route_type"}

    known = KNOWN_BRT_ROUTES.get(str(ntd_id))
    if known:
        present_ids = set(routes["route_short_name"].cast(pl.Utf8)) | set(
            routes["route_id"].cast(pl.Utf8)
        )
        stale = known - present_ids
        if stale:
            # Automatic integrity check, every download: a KNOWN_BRT_ROUTES
            # identifier that verified fine against transit.land on the day
            # it was seeded can still go stale later if the agency renames
            # or renumbers the line -- surface that immediately rather than
            # silently under-matching.
            logger.warning(
                f"NTD BRT feed '{ntd_id}': KNOWN_BRT_ROUTES has {sorted(stale)} but "
                f"none of these appear in this download's routes.txt (route_short_name/"
                "route_id) -- the agency may have renamed/renumbered this line since "
                "KNOWN_BRT_ROUTES was seeded. Verify and update the table."
            )

        mask = pl.col("route_short_name").cast(pl.Utf8).is_in(list(known)) | pl.col(
            "route_id"
        ).cast(pl.Utf8).is_in(list(known))
        n_matched = routes.filter(mask).height
        if n_matched:
            routes = routes.with_columns(
                pl.when(mask).then(pl.lit(BRT_ROUTE_TYPE)).otherwise(pl.col("route_type")).alias(
                    "route_type"
                )
            )
            routes.write_csv(routes_path)
            logger.info(
                f"NTD BRT feed '{ntd_id}': mixed route_type ({unique_types}) -- overwrote "
                f"{n_matched} known BRT route(s) to BRT_ROUTE_TYPE={BRT_ROUTE_TYPE} via "
                "KNOWN_BRT_ROUTES."
            )
            return {"overwritten": n_matched, "matched_by": "known_routes"}

    logger.warning(
        f"NTD BRT feed '{ntd_id}': route_type={unique_types}, mixes_with_plain_bus="
        f"{mixes_with_plain_bus}, no KNOWN_BRT_ROUTES entry -- needs manual "
        "route-by-route review. Left unchanged."
    )
    return {"overwritten": 0, "matched_by": "none"}


def apply_brt_overrides_for_feed(
    gtfs_dir: Union[str, Path], ntd_rows: List[Dict[str, object]]
) -> Dict[str, object]:
    """Apply the BRT override to a downloaded feed if any of its NTD rows say BRT.

    Args:
        gtfs_dir: Path to the extracted GTFS feed directory.
        ntd_rows: EVERY NTD row (raw dicts, as in
            `GTFSFeedMetadata.raw["ntd"]`) whose `download_url` points at
            this same `gtfs_dir` -- not just its BRT row(s), since telling
            whether BRT shares the feed with plain bus service requires
            seeing every mode NTD lists against this feed URL.

    Returns:
        The result of `resolve_and_apply_brt`, or
        `{"overwritten": 0, "matched_by": "not_brt"}` if none of
        `ntd_rows` is BRT.
    """
    feed_ntd_modes = {r.get("mode_name") for r in ntd_rows}
    if "Bus Rapid Transit" not in feed_ntd_modes:
        return {"overwritten": 0, "matched_by": "not_brt"}

    brt_rows = [r for r in ntd_rows if r.get("mode_name") == "Bus Rapid Transit"]
    ntd_id = str(brt_rows[0].get("ntd_id", ""))
    return resolve_and_apply_brt(gtfs_dir, ntd_id, feed_ntd_modes)
