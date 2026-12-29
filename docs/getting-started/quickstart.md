# Quickstart

Download the official feeds of an area (Mobility Database catalog, no key) and get the headway at each station.

```python
import datetime as dt
from shapely.geometry import box
import geopandas as gpd
from pyGTFSHandler import Feed
from pyGTFSHandler.downloaders import MobilityDatabaseCatalog

area = gpd.GeoDataFrame(geometry=[box(-71.12, 42.36, -71.09, 42.38)], crs=4326)   # Cambridge, MA
catalog = MobilityDatabaseCatalog()
paths = catalog.download_feeds(catalog.search_feeds(area, official_only=True), "gtfs")

day = dt.date.today() + dt.timedelta(days=1)
feed = Feed(paths, aoi=area, start_date=day, end_date=day, stop_group_distance=20)
headway = feed.get_headway_at_stops(day, dt.time(7), dt.time(10), by="route_id", how="add")
print(headway.head())
```

Next: [feed analysis](../guide/feed.md).
