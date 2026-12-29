# Feed analysis

`Feed` joins the GTFS tables of one or more feeds into `feed.lf`, a Polars `LazyFrame`.

| Method | Result |
|---|---|
| `get_headway_at_stops` | headway per station |
| `get_headway_at_edges` | headway per stop-to-stop segment |
| `get_speed_at_stops` | speed per station |
| `get_speed_at_edges` | speed per segment |

Filters of `Feed(...)`: `aoi`, `start_date`, `end_date`, `start_time`, `end_time`, `route_types`, `route_ids`, `stop_ids`.

## Several feeds

| Need | Use |
|---|---|
| one service in several feeds, counted once | `resolve_feed_conflicts` (default on, when one service day is loaded); compared in `feed.feed_conflicts` |
| duplicate or competitor | `feed.agency_pairs`; your own answer: `known_agencies={("A", "B"): False}`; the law of a country: `may_compete=function` |
| day of one feed | `service_day.own_day` |
| feeds that can share a day | `feed_groups.feed_groups` |

In doubt two agencies on one route are duplicates; local services never compete, regional and national ones only if nothing links them. Rules and examples: [duplicate or competitor](../theory/stop-patterns.md#duplicate-or-competitor).

## Map

`from pyGTFSHandler.maps import route_map`.

Math: [headway](../theory/headway.md), [speed](../theory/speed.md), [directions](../theory/directions.md).
