# Directions

| Column | From | Used by |
|---|---|---|
| `direction_id` | [stop pattern](stop-patterns.md) | `by="route_id"` |
| `shape_direction_id` | bearings at the station | `by="shape_direction"` |

Bearing from point 1 to 2 (latitude $\varphi$, longitude $\lambda$):

$$\theta=\operatorname{atan2}(\sin\Delta\lambda\cos\varphi_2,\;\cos\varphi_1\sin\varphi_2-\sin\varphi_1\cos\varphi_2\cos\Delta\lambda)$$

The departures of a station are split at the widest gap of their bearings and the opposite ones ([details](../methodology/direction-headway.md)).

**Example.** Bearings 80°, 95°, 262°, 270° at a Cambridge station: eastbound and westbound.
