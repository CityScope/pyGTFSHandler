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

### Duplicate or competitor

Two agencies of different feeds can call at the same stops because both publish **one service** (an authority and its operator), or because they **compete** (two high-speed railways). Most are one service, so in doubt they are duplicates.

1. **Proof.** They are one service on every pattern they share if any of these holds:

    | Proof | Limit |
    |---|---|
    | two names with the same phone, mail or web site, which no other agency of either feed gives | |
    | departures in the same minute from the first common station | ≥ 50 % of the shorter timetable |
    | same line number (`L-191` = `0191`) | ≥ 50 % of trips |
    | same agency name, and same line name or none | ≥ 50 % of trips |

2. **Same route.** Without proof, only routes that both run whole are compared (each has 90 % of the stations of the other). A line inside a longer one is another line: both stay.
3. **Competition.** They compete on a route only if every condition of its column holds. Else they are one service, also when the timetables differ: one of them can be out of date.

    | Condition | Local: up to 50 km | Regional: 50 to 100 km | National: over 100 km |
    |---|---|---|---|
    | can compete | never | yes | yes |
    | the law of the country allows it (`may_compete`) | | yes, or no law given | yes, or no law given |
    | departures in the same minute | | none | none |
    | in common in agency name, line numbers, contacts, agency ids, route ids | | nothing | nothing |
    | sources | | both known to be private | not both public |
    | agency ids | | both given and different | can be missing |
    | travel times between stations | | differ by more than 1 minute | differ by more than 1 minute, or both give route ids and they differ |

| Term | Meaning |
|---|---|
| Length | diagonal of the box around all stops of the route, also outside the loaded area; the longer of both |
| Same minute | the timetables are paired one to one, a minute either way; on routes of 2 stations or more. Only the first station: authorities and operators estimate the later times differently |
| Travel times | usual time from the first common station to each of the others |
| Public source | words of the agency or publisher name (authority, consortium, council, ...), a government site, or a contact that 3 agencies or more of the feed give |
| Private source | the legal form of a company in the agency name (S.A., Ltd, GmbH, ...). Neither: unknown |
| Ids | equal ids of fewer than 3 characters say nothing: "1" is in every feed |

| Example | Result |
|---|---|
| authority and operator, 92 % of departures in the same minute, other travel times | one service (proof) |
| operator under two names, one timetable moved by some minutes, 4 km | one service (local) |
| two private coach companies, 80 km, other names, ids and travel times, no common departure | compete |
| the same, but one agency has no id | one service |
| two high-speed railways, 600 km, other names and route ids, no common departure | compete |

What is removed next are single trips, never a whole feed: each trip of the duplicate is paired with one trip that stays.

Where the law gives most services to one operator, `may_compete` names the routes that can have competitors. All others are never competitors.

```python
def may_compete(folder):          # of each feed: the route_ids that may have competitors
    facts = route_facts(folder)   # pyGTFSHandler.utils.feed_metadata: route_id, route_type, kmh, lon, lat
    return facts.filter(pl.col("kmh") >= 100)["route_id"].to_list()

Feed(folders, start_date=day, end_date=day, may_compete=may_compete)
```

```python
feed = Feed(folders, start_date=day, end_date=day)
feed.agency_pairs      # evidence; one: proved, patterns: taken as one service, competing: patterns where they compete
feed.feed_conflicts    # compared feeds, trips kept and removed

Feed(folders, ..., known_agencies={("Agency A", "Agency B"): False})   # they compete (True: one service)
Feed(folders, ..., resolve_feed_conflicts=False)                       # keep every trip of every feed
```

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
