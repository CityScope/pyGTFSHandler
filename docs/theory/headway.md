# Headway

Time between departures. `Feed.get_headway_at_stops`, window length $T$, gaps $g_i$, plus one edge gap (first departure − start + end − last), so $\sum g_i=T$:

$$H=\frac{\sum g_i^2}{T}$$

The gap seen by a random arrival; above the mean gap when irregular. Minutes. Not a harmonic mean.

| `how` | Result |
|---|---|
| `"all"` | per route or direction |
| `"best"` | smallest $H$ |
| `"add"` | $H=1/\sum_k(1/H_k)$ |

`"add"` adds frequencies, assuming interchangeable lines; it ignores their offset. With `mix_directions=False` it then keeps the best direction. `by="shape_direction"` groups by travel direction ([details](../methodology/direction-headway.md)). Last stops are excluded.

**Example.** At a Cambridge stop, 07:00-08:00: departures 07:10, 07:20, 07:50. Gaps 10, 30, edge 20: $H=1400/60=23.3$ min (mean gap 20). Lines of 10 and 15 min combine to 6 min.
