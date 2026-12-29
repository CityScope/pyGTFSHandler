# Stop patterns and feeds

## Stop patterns

Trips of one mode that call at the same stations (`parent_station`) in the same order, whatever their route or feed. Consecutive repeats of a station count once.

For a shorter sequence $A$ and a longer one $B$: $s$ stations of $A$ are found in order in $B$, and $k$ stations of $B$ are skipped between the first and the last of them. One pattern needs both:

$$\frac{s}{|A|}\ge 0.9\qquad\frac{s}{s+k}\ge 0.9$$

| Case (B = `abcde`) | Same pattern |
|---|---|
| `bcd` (short turn) | yes |
| `ace` (skips stations) | no: $s/(s+k)=0.6$ |

Sequences are taken longest first; each joins a longer pattern it matches, else starts one.

A sequence can match several patterns (the trunk of two branches). For each `route_id` it gets the pattern that most of the route's other trips have for certain; without one, the pattern with the largest sum of both shares, then the one with most trips.

Each feed places a stop on its own point: stations with stops of two feeds within 150 m count as the same one.
 Column `stop_pattern_id`: mode and a hash of the stations.

## Direction

`direction_id` of the file is replaced. Two patterns are the two directions of one if the shorter one, reversed:

* meets both conditions against the longer one, or
* has at least 50 % of its stations in it in order, more than forwards, and they share a `route_id`.

`0` is the direction with most trips, `1` the other. It is relative to the pattern, not to the compass.

## Same service in several feeds

Applied when one service day is chosen (`start_date == end_date` with `dedupe_trips`, or `feed.dedupe_trips_for_day(day)`) and `resolve_feed_conflicts=True`.

### One service or two companies

The agency name does not tell: an authority and its operator are two names for one bus, and two companies can share every stop. Two agencies of different feeds are compared over all the patterns they share. They publish **one service** if any of these holds:

| Evidence | Share of trips |
|---|---|
| a whole route of 8 stations or more that the other also runs (90 % of the stations, both ways) | ≥ 50 % |
| the lines have the same number (`L-191` = `0191`) | ≥ 50 % |
| a trip of the other is at 90 % of the stations within 2 minutes | ≥ 50 %, or ≥ 10 % of the trips with 5 stations or more |
| same agency name, and same line name or none | ≥ 50 % |

The first needs no names and no times: companies compete between a few stations, not at every stop of a long line. Otherwise they compete and both stay (two high-speed railways, two coach companies between two cities). Limit: where the law lets two bus companies run the same long urban line, they are taken as one; `resolve_feed_conflicts=False` keeps both. `feed.agency_pairs` lists the shares and the result (`one`).

### Which feed

Per pattern, service and feed, with $t_0$, $t_1$ the first and last departure, $n$ the runs and $w$ the directions:

$$h=\frac{t_1-t_0}{n/w}\qquad I=\left[t_0-\tfrac h2,\;t_1+\tfrac h2\right]\bmod 24\,\text{h}$$

Among the sets $S$ of feeds whose intervals do not overlap, the pattern is kept in

$$S^*=\arg\max_S\sum_{f\in S}n_f$$

So a day and a night feed both stay. Ties: fewer feeds. Above 12 feeds, feeds are added from most to fewest runs. `feed.feed_conflicts` lists the compared feeds (`n_trips`, `headway_s`, `kept`, `n_removed`).

### Which trips

Per direction, each trip of the other feeds is paired with one trip of $S^*$, nearest in time, that has 90 % of its stations or the reverse. Of each pair the trip with fewer stations is removed; if equal, that of the other feed. A trip without a pair stays. So a long line replaces a short one, and a frequent short line keeps the trips the long one does not cover: no stop has less service than in $S^*$.

Where a feed gives a frequency instead of trips, its trips are removed when $S^*$ serves 90 % of their stations.

Trips left in different patterns are removed when one trip of another feed calls at 90 % of their stations within 2 minutes of the same times, unless the agencies compete. The trip with more stations stays.

## Days and feed groups

`service_day.own_day` is the day of one feed. Its service on a day is the mean over its lines of the share of their usual departures that run, each line weighted by the square root of its size.

`feed_groups.feed_groups` finds feeds that can share a day:

1. A feed accepts Tuesdays to Thursdays, within a year of its own day, with at least 90 % of the service of that day, no public holiday and at most 5 points more doubled departures.
2. The day accepted by most feeds makes a group (ties: most service, then nearest to their own days).
3. Repeat with the feeds left.

```python
from pyGTFSHandler.feed_groups import feed_groups

groups = feed_groups(folders, near="2026-10-14", first="2026-09-01", last="2026-11-30")
```

Unzipped feed folders. Columns: `feed`, `group`, `day`, `service`, `path`, `own_day`, `error`.
