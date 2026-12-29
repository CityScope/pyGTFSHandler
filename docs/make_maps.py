"""Write the route map of the docs (`docs/maps/route_map.html`): the Seville metro, a real feed; offline, a few seconds.

    python docs/make_maps.py
"""
import datetime
from pathlib import Path

from pyGTFSHandler import Feed
from pyGTFSHandler.maps import route_map

OUT = Path(__file__).resolve().parent / "maps"
METRO = Path(__file__).resolve().parents[1] / "tests" / "sevilla_data" / "20260415_100019_Metro_Sevilla.zip"   # the Seville metro: a real feed of 17 KB


def main() -> None:
    """Build the route map of the Seville metro."""
    OUT.mkdir(exist_ok=True)
    route_map(Feed(METRO), datetime.date(2025, 3, 4), zoom_start=12).save(str(OUT / "route_map.html"))


if __name__ == "__main__":
    main()
