---
title: pyGTFSHandler
headline: "GTFS timetables, fast"
lead: "Load feeds with Polars; get headways, speeds and directions at stops and edges."
start: getting-started/installation/
examples: examples/
map: examples/cambridge_result.html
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
