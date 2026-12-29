# Direction & Headway Methodology

Worked figures: [methodology notebook](../examples/headway_and_direction_methodology.ipynb).

## Grouping departures

`by="route_id"` groups by route and `direction_id`, so the result depends on how lines are numbered. On a Y network (trunk `S1-S2-S3`, two branches, 10 min each, 5 min apart) the trunk headway is 10 min with two `route_id` and 5 min with one. `by="shape_direction"` groups by the bearing at the station: 5 min in both.

![The Y-shaped network: one trunk, two branches](../assets/img/network_y_shape.jpg)

![Reported trunk headway by grouping](../assets/img/headway_grouping_comparison.jpg)

## 1. Bearing at a station

Each departure has a forward and a backward bearing; `direction_method` sets the one used:

| `direction_method` | Bearing |
|---|---|
| `"both"` (default) | halfway between forward and reversed backward |
| `"forward"` | forward |
| `"backward"` | reversed backward |

## 2. Sectors: the widest gap

The bearings of a station and their opposites are sorted, $\theta_1<\dots<\theta_n$, and split at the middle of the widest gap:

$$
\text{split}=\theta_i+\frac{\theta_{i+1}-\theta_i}{2},\qquad i=\arg\max_i(\theta_{i+1}-\theta_i)
$$

`n_divisions=k` makes $2k$ sectors (for even $k$ the split is turned by $90°/k$):

$$
\text{sector}(\theta)=\left\lfloor\frac{\big((\theta-\text{split})\bmod 360°\big)\,2k}{360°}\right\rfloor
$$

A higher `n_divisions` separates only branches whose bearings differ enough.

## 3. `direction_id`

It does not use bearings: see [stop patterns](../theory/stop-patterns.md#direction).

## 4. Headway ("mean interval") at stops

`FeedAnalysisMixin.get_headway_at_stops` (and the edge-level counterpart,
`FeedEdgeAnalysisMixin.get_headway_at_edges`) summarize a stop's departure
times within a `[start, end]` window into a single "headway" number. This is
**not** a plain average of the gaps between departures — it is an RMS-style
statistic that penalizes irregular spacing more than a plain average would.

For sorted departures $d_1 < d_2 < \dots < d_n$ within
$[\text{start}, \text{end}]$, define the wrap-around gap that combines the
wait before the first departure and the wait after the last one:

$$
g_0 = (d_1 - \text{start}) + (\text{end} - d_n)
$$

and the interior gaps $g_i = d_i - d_{i-1}$ for $i = 2, \dots, n$. Then:

$$
\text{headway} = \frac{g_0^2 + \sum_{i=2}^{n} g_i^2}{\text{end} - \text{start}}
$$

Three schedules with the *same* average gap (600s, i.e. one bus every 10
minutes on average across 6 departures/hour) score very differently:

| Schedule | Departures (s) | Plain mean gap | RMS headway |
|---|---|---|---|
| perfectly regular | 0, 600, 1200, 1800, 2400, 3000, 3600 | 600s | 600s |
| one big gap | 0, 120, 240, 360, 480, 600, 3600 | 600s | much larger |
| bursty (clustered) | 0, 60, 120, 180, 3300, 3360, 3600 | 600s | much larger |

Squaring (RMS, not mean) reflects the *inspection paradox*: a rider arriving
at a random time is more likely to land inside a long gap, so long gaps should
weigh more than short ones of the same total duration.

### Combining two independent, differently-timed services

Pooling two services with different, but commensurate, headways is **not**
their plain average or their harmonic mean under random-phase assumptions —
because their relative phase is fixed and known, not random. Example: shape 1
every 10 minutes from t=0, shape 2 every 20 minutes from t=5 (5-minute
offset), over a long window. The combined departures repeat exactly every
$\mathrm{lcm}(10, 20) = 20$ minutes with gap pattern `[5, 5, 10]` (minutes), so:

$$
\text{headway} = \frac{5^2 + 5^2 + 10^2}{5+5+10} = 7.5 \text{ min}
$$

— smaller than either service alone (pooling more services should mean more
frequent overall service), but neither the naive average (`(10+20)/2 = 15`)
nor the random-phase harmonic combination ($1/(1/10+1/20) \approx 6.67$).

![A 10-minute and a 20-minute service, offset by 5 minutes, on the same trunk edge](../assets/img/combined_departures_timeline.jpg)

### `how`: combining sectors at a stop

Sectors $i$ and $i+k$ are opposite ends of one street: `shape_direction_group_id = i % k`.

| `how` | Result per station |
|---|---|
| `"all"` | one row per sector |
| `"best"` | the smallest headway of all sectors |
| `"add"` | $H=1/\sum_g 1/H_g$ over the groups |

With `mix_directions=False`, `"add"` first keeps the smallest headway of each group.
