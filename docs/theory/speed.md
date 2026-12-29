# Speed

**Commercial speed** = distance / time, stops included ([TCQSM 2013](references.md#tcqsm)).

`Feed.get_speed_at_stops` measures it around a stop, `window_min` (15) minutes each way, cut at trip ends:

$$v=\frac{d_{before}+d_{after}}{t_{before}+t_{after}}$$

`distance="straight"` (default) is how fast a rider gets away; detours lower it. `"shape"` follows the route. `how="mean"` divides total distance by total time. Per segment: [Edges](../methodology/edges-filtering.md).

**Example.** A Cambridge bus is 4 km away 15 min before and 5 km 15 min after: 18 km/h.
