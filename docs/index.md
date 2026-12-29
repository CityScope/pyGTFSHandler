---
title: pyGTFSHandler
headline: "GTFS timetables, fast"
lead: "Load feeds with Polars; get headways, speeds and directions at stops and edges."
start: getting-started/installation/
examples: examples/
art: "Transit lines of Cambridge with stops sized by frequency"
steps:
  - title: Download
    text: "Feeds of an area from public catalogs."
    code: "downloaders"
  - title: Load
    text: "One schedule table from one or more feeds."
    code: "Feed()"
  - title: Analyse
    text: "Headway and speed by route or direction."
    code: "get_headway_at_stops()"
  - title: Map
    text: "Routes and stops."
    code: "route_map()"
install: |
  pip install "pygtfshandler @ git+https://github.com/CityScope/pyGTFSHandler.git"
usage: |
  from pyGTFSHandler import Feed
  
  feed = Feed("gtfs_folder", stop_group_distance=20)
  feed.get_headway_at_stops(day, by="shape_direction")
---

## Maps

Seville metro.

<iframe src="maps/route_map.html" title="Route map" style="width:100%;height:420px;border:1px solid #e6e6e6"></iframe>
