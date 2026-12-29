# -*- coding: utf-8 -*-
"""Downloaders of GTFS feeds, all subclasses of ``downloaders.base.BaseGTFSDownloader``.

Each takes an optional ``api_key`` (else its environment variable), has ``search_feeds()`` returning
``GTFSFeedMetadata`` and ``download_feeds(feeds, download_folder, ...)``.

- ``mobility_database.MobilityDatabaseDownloader``: Mobility Database (https://mobilitydatabase.org).
- ``mobility_database_catalog.MobilityDatabaseCatalog``: the same from its public file, without a key.
- ``transitland.TransitLandDownloader``: Transitland (https://www.transit.land).
- ``spain.NAPDownloader``: Spain's National Access Point (https://nap.transportes.gob.es).
- ``downloaders.<country>``: other countries; coverage in pyCensus ``docs/countries/<country>.md``.

Shared helpers are in ``downloaders.utils``, country-specific ones in that country's package.
"""

import importlib
import pkgutil

#: the packages of the countries (and ``osm``) that are installed, each imported as ``downloaders.<country>``
COUNTRIES = sorted(m.name for m in pkgutil.iter_modules(__path__) if m.ispkg and m.name != "utils")
for _name in COUNTRIES:
    importlib.import_module(f"{__name__}.{_name}")

# after the countries: the catalogues share helpers with Spain's package
from .base import BaseGTFSDownloader  # noqa: E402
from .mobility_database import MobilityDatabaseDownloader  # noqa: E402
from .mobility_database_catalog import MobilityDatabaseCatalog  # noqa: E402
from .transitland import TransitLandDownloader  # noqa: E402

__all__ = ["BaseGTFSDownloader", "MobilityDatabaseDownloader", "MobilityDatabaseCatalog", "TransitLandDownloader", *COUNTRIES]
