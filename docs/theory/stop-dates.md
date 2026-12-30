# Stop opening dates

`pyGTFSHandler.utils.stop_dates` matches the stops of a feed to the dated stations of
[pygeofeatures](https://github.com/CityScope/pyGeoFeatures) (Wikidata, then OpenStreetMap).

```python
from pyGTFSHandler.utils.stop_dates import existed_at, stop_dates

dates = stop_dates(stops)  # stop_id, stop_name, stop_lat, stop_lon, mode, parent_station
existed = existed_at(dates, "2018-05-01")  # True, False or null
```

| Step | Rule |
|---|---|
| Group | stops of one `parent_station` and mode: one result, at their mean position |
| Mode | rail, metro, tram, bus (from the name or the route type); only stations of the same mode; other modes: no date |
| Candidates | stations not closed, within 2 D (D: rail 300 m, metro 200 m, tram 100 m, bus 50 m) |
| `name` | name similarity of 85 or more (no accents, punctuation or generic words) |
| `near` | otherwise the nearest station, if within D / 2 |
| Sources | earliest date; a date as late as a known rebuild or reopening is none ([rules](https://cityscope.github.io/pyGeoFeatures/guide/opening_dates/)) |
| `road` | bus stops without a date, only with a road table: the road date is a lower bound |

A station of several modes takes the date of the mode of the stop.

`existed_at` is null when there is no date, when a year or month holds the day, and where the bound does not decide
(`lower`: not before the date; `upper`: on or before it).

Limits: a date is that of the station, not of each line serving it. A renamed or rebuilt station may carry the date of either.
