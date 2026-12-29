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
| same line in several feeds | `resolve_feed_conflicts` (default on); compared in `feed.feed_conflicts` |
| day of one feed | `service_day.own_day` |
| feeds that can share a day | `feed_groups.feed_groups` |

Rules: [stop patterns and feeds](../theory/stop-patterns.md).

## Map

`from pyGTFSHandler.maps import route_map`.

Math: [headway](../theory/headway.md), [speed](../theory/speed.md), [directions](../theory/directions.md).
