"""Write the small interactive maps of the docs (`docs/maps/*.html`): the Seville metro (a real feed) and a tiny synthetic feed with a direction conflict; offline, a few seconds.

    python docs/make_maps.py
"""
import datetime
import tempfile
from pathlib import Path

from pyGTFSHandler import Feed
from pyGTFSHandler.maps import conflict_map, route_map
from pyGTFSHandler.plots.example_notebooks import write_direction_issue_feed

OUT = Path(__file__).resolve().parent / "maps"
METRO = Path(__file__).resolve().parents[1] / "tests" / "sevilla_data" / "20260415_100019_Metro_Sevilla.zip"   # the Seville metro: a real feed of 17 KB


def main() -> None:
    """Build the route map of the Seville metro and the direction-conflict map of the conflict feed."""
    OUT.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    route_map(Feed(METRO), datetime.date(2025, 3, 4), zoom_start=12).save(str(OUT / "route_map.html"))
    conflict_map(Feed(write_direction_issue_feed(tmp / "conflict")), zoom_start=4).save(str(OUT / "conflict_map.html"))


if __name__ == "__main__":
    main()
