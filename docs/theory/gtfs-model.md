# GTFS model

The General Transit Feed Specification is a set of tables of **scheduled** service ([reference](https://gtfs.org/documentation/schedule/reference/), [format](../gtfs-format.md), [Wong 2013](references.md#wonggtfs)).

| Table | Row |
|---|---|
| `stops` | stop, platform or station |
| `routes` | a line |
| `trips` | one run, with a `service_id` |
| `stop_times` | a trip at a stop |
| `calendar`, `calendar_dates` | active days |
| `shapes` | path |
| `frequencies` | repeat every $h$ seconds |

`Feed` joins them. `parent_station` groups platforms. Times may exceed 24:00.

**Example.** A Cambridge, MA bus trip with `frequencies` 07:00-08:00 every 600 s runs six times.
