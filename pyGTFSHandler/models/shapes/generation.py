"""Generating shapes."""
import math
from typing import Optional
import polars as pl
from ...utils import geo_polars






class _ShapesGenerationMixin:
    """Generating shapes and shape columns when a feed lacks them."""

    def _generate_shape_direction_column(self, stop_shapes):
        """
        Generate a new column 'shape_direction' in the stop_shapes LazyFrame,
        representing the approximate direction of shape segments in degrees,
        rounded to the nearest multiple of `round` degrees (default 10º).

        The direction is calculated based on the angle between the current
        stop point and the mean position of all other stops on the same shape,
        effectively estimating the direction of travel at each stop.

        Args:
            stop_shapes (pl.LazyFrame): A Polars LazyFrame containing shape points with
                columns including 'shape_id', 'stop_sequence', 'shape_pt_lat', 'shape_pt_lon'.
            round (int, optional): The degree rounding factor to quantize directions.
                Defaults to 10.

        Returns:
            pl.LazyFrame: The input LazyFrame with an additional column 'shape_direction',
            which is the rounded direction in degrees [0, 360).
        """
        deg2rad = math.pi / 180  # conversion factor degrees to radians
        rad2deg = 180 / math.pi  # conversion factor radians to degrees

        # Calculate cumulative mean latitude and longitude including the current stop.
        # cum_sum / n_stops gives running average for each shape_id group.

        stop_shapes = stop_shapes.with_columns(
                pl.col("shape_pt_lat").cast(float,strict=False),
                pl.col("shape_pt_lon").cast(float,strict=False),
                pl.col("stop_sequence").cast(int,strict=False),
        ).drop_nulls(["shape_pt_lat","shape_pt_lon", "stop_sequence"]).filter(
            pl.col("shape_pt_lat").is_finite() &
            pl.col("shape_pt_lon").is_finite()
        )

        stop_shapes = (
            stop_shapes.sort(["shape_id", "stop_sequence"], descending=True)
            .with_columns(
                [
                    (pl.col("shape_pt_lat").cum_sum().over("shape_id")).alias(
                        "mean_lat"
                    ),
                    (pl.col("shape_pt_lon").cum_sum().over("shape_id")).alias(
                        "mean_lon"
                    ),
                    (
                        pl.col("stop_sequence").max().over("shape_id")
                        - pl.col("stop_sequence")
                    ).alias("stop_sequence_rev"),
                ]
            )
            .collect()
            .lazy()
            .sort(["shape_id", "stop_sequence_rev"], descending=True)
            .with_columns(
                [
                    (pl.col("shape_pt_lat").cum_sum().over("shape_id")).alias(
                        "mean_lat_rev"
                    ),
                    (pl.col("shape_pt_lon").cum_sum().over("shape_id")).alias(
                        "mean_lon_rev"
                    ),
                ]
            )
        )

        # Recalculate mean_lat and mean_lon to exclude the current point.
        # Formula: ((n * mean) - current_value) / (n - 1)
        stop_shapes = stop_shapes.with_columns(
            [
                (
                    (pl.col("mean_lat") - pl.col("shape_pt_lat"))
                    / (pl.col("stop_sequence_rev"))
                ).alias("mean_lat"),
                (
                    (pl.col("mean_lon") - pl.col("shape_pt_lon"))
                    / (pl.col("stop_sequence_rev"))
                ).alias("mean_lon"),
                (
                    (pl.col("mean_lat_rev") - pl.col("shape_pt_lat"))
                    / (pl.col("stop_sequence"))
                ).alias("mean_lat_rev"),
                (
                    (pl.col("mean_lon_rev") - pl.col("shape_pt_lon"))
                    / (pl.col("stop_sequence"))
                ).alias("mean_lon_rev"),
            ]
        )

        # Calculate the angle in degrees from north to the vector from current point to the mean of others.
        # Using spherical trigonometry (arctan2 formula adapted for lat/lon).
        # The angle is normalized to [0, 360) degrees and rounded to nearest multiple of `round`.
        stop_shapes = (
            stop_shapes.with_columns(
                [
                    # radians
                    ((pl.col("mean_lon") - pl.col("shape_pt_lon")) * deg2rad).alias(
                        "dlon_rad"
                    ),
                    (pl.col("shape_pt_lat") * deg2rad).alias("lat1_rad"),
                    (pl.col("mean_lat") * deg2rad).alias("lat2_rad"),
                    ((pl.col("mean_lon_rev") - pl.col("shape_pt_lon")) * deg2rad).alias(
                        "dlon_rad_rev"
                    ),
                    (pl.col("mean_lat_rev") * deg2rad).alias("lat2_rad_rev"),
                ]
            )
            .with_columns(
                [
                    # calculate y and x
                    (pl.col("dlon_rad").sin() * pl.col("lat2_rad").cos()).alias("y"),
                    (
                        pl.col("lat1_rad").cos() * pl.col("lat2_rad").sin()
                        - pl.col("lat1_rad").sin()
                        * pl.col("lat2_rad").cos()
                        * pl.col("dlon_rad").cos()
                    ).alias("x"),
                    (pl.col("dlon_rad_rev").sin() * pl.col("lat2_rad_rev").cos()).alias(
                        "y_rev"
                    ),
                    (
                        pl.col("lat1_rad").cos() * pl.col("lat2_rad_rev").sin()
                        - pl.col("lat1_rad").sin()
                        * pl.col("lat2_rad_rev").cos()
                        * pl.col("dlon_rad_rev").cos()
                    ).alias("x_rev"),
                ]
            )
            .with_columns(
                [
                    # angle and direction
                    (
                        (rad2deg * pl.arctan2(pl.col("y"), pl.col("x")) + 360) % 360
                    ).alias("shape_direction"),
                    (
                        (rad2deg * pl.arctan2(pl.col("y_rev"), pl.col("x_rev")) + 360)
                        % 360
                    ).alias("shape_direction_backwards"),
                ]
            )
            .drop(
                "mean_lat",
                "mean_lon",
                "dlon_rad",
                "lat1_rad",
                "lat2_rad",
                "y",
                "x",
                "mean_lat_rev",
                "mean_lon_rev",
                "dlon_rad_rev",
                "lat2_rad_rev",
                "y_rev",
                "x_rev",
            )
        )

        return stop_shapes

    def _generate_shapes_file(self, stops_lf, trip_shape_ids_lf, raw_shapes_lf: Optional[pl.LazyFrame]):
        """Builds the combined per-`shape_id` point sequence (real shape
        points + inserted stops where real geometry is available, or just
        the stops themselves as a straight line otherwise)."""
        trip_shape_ids_lf = (
            trip_shape_ids_lf.select(["shape_id", "real_shape_id", "stop_ids", "stop_sequence"])
            .explode(["stop_ids", "stop_sequence"])
            .rename({"stop_ids": "stop_id"})
        )

        trip_shape_ids_lf = trip_shape_ids_lf.join(
            stops_lf.select("stop_id", "stop_lat", "stop_lon"),
            on=["stop_id"],
            how="left",
        ).with_columns(
            pl.col("stop_lat").cast(pl.Float64, strict=False),
            pl.col("stop_lon").cast(pl.Float64, strict=False),
            pl.col("stop_sequence").cast(pl.Int64, strict=False),
        ).drop_nulls(["stop_lat", "stop_lon", "stop_sequence"])

        # Split synthetic shape groups into those with usable real geometry
        # (their `real_shape_id` exists in `shapes.txt`, with >=2 points) and
        # those that must fall back to a straight line between stops.
        if raw_shapes_lf is not None:
            real_shape_point_counts = raw_shapes_lf.group_by("shape_id").agg(pl.len().alias("n_points"))
            groups_with_real_shape = (
                trip_shape_ids_lf.select("shape_id", "real_shape_id")
                .unique()
                .filter(pl.col("real_shape_id").is_not_null())
                .join(
                    real_shape_point_counts.rename({"shape_id": "real_shape_id"}),
                    on="real_shape_id",
                    how="inner",
                )
                .filter(pl.col("n_points") >= 2)
                .select("shape_id", "real_shape_id")
                .collect()
            )
        else:
            groups_with_real_shape = pl.DataFrame(schema={"shape_id": pl.Utf8, "real_shape_id": pl.Utf8})

        real_geometry_shape_ids = set(groups_with_real_shape["shape_id"].to_list())
        # Stashed for `load()` to stamp onto `self.gdf` as `has_real_geometry`
        # -- see that assignment's own comment for why callers need this.
        self._real_geometry_shape_ids = real_geometry_shape_ids

        fallback_stops = trip_shape_ids_lf.filter(~pl.col("shape_id").is_in(list(real_geometry_shape_ids)))
        fallback_points = self._stops_as_straight_line_shape(fallback_stops)

        if not real_geometry_shape_ids:
            return self._generate_shape_dist_traveled_column(fallback_points)

        real_geometry_stops = trip_shape_ids_lf.join(
            groups_with_real_shape.lazy(), on=["shape_id", "real_shape_id"], how="inner"
        )
        inserted_stop_points = self._insert_stops_into_real_shapes(
            real_geometry_stops, raw_shapes_lf, groups_with_real_shape
        )

        # The real shape's own vertices must be kept too (not just the
        # inserted stops) -- otherwise the polyline collapses to however few
        # stops there are, losing exactly the real-geometry detail this is
        # meant to preserve.
        real_shape_vertices = (
            raw_shapes_lf.join(
                groups_with_real_shape.lazy().rename({"real_shape_id": "shape_id", "shape_id": "synthetic_shape_id"}),
                on="shape_id",
                how="inner",
            )
            .select(
                pl.col("synthetic_shape_id").alias("shape_id"),
                pl.lit(None, dtype=pl.Utf8).alias("stop_id"),
                pl.lit(None, dtype=pl.Int64).alias("stop_sequence"),
                "shape_pt_sequence",
                "shape_pt_lat",
                "shape_pt_lon",
            )
        )

        real_geometry_points = pl.concat(
            [real_shape_vertices, inserted_stop_points], how="diagonal_relaxed"
        )

        combined = pl.concat(
            [fallback_points, real_geometry_points], how="diagonal_relaxed"
        )
        return self._generate_shape_dist_traveled_column(combined)

    def _stops_as_straight_line_shape(self, stops: pl.LazyFrame) -> pl.LazyFrame:
        """The pre-refactor fallback: each stop becomes a shape point,
        connected in stop_sequence order (a straight line between stops)."""
        return (
            stops.select(["shape_id", "stop_id", "stop_sequence", "stop_lat", "stop_lon"])
            .rename({"stop_lat": "shape_pt_lat", "stop_lon": "shape_pt_lon"})
            .with_columns(
                pl.col("stop_sequence").alias("shape_pt_sequence"),
            )
        )

    def _insert_stops_into_real_shapes(
        self,
        stops: pl.LazyFrame,
        raw_shapes_lf: pl.LazyFrame,
        groups_with_real_shape: pl.DataFrame,
    ) -> pl.LazyFrame:
        """For each synthetic `shape_id` with real polyline points, inserts
        its stops as vertices at their nearest-segment position along that
        polyline -- entirely in polars, no shapely.

        How it works: the real shape's points define consecutive segments
        (`shift(-1)` per `real_shape_id`, ordered by `shape_pt_sequence`).
        Each *distinct* `(real_shape_id, stop_id)` pair is joined against
        every segment of that real shape (bounded -- typically dozens of
        points per route, not a feed-wide cross join) and, using a local
        planar approximation (equirectangular projection centered on each
        segment), we compute the projection scalar `t` (clamped to `[0,
        1]`) and perpendicular offset; the nearest segment per stop is the
        row with minimum perpendicular offset. The stop's position within
        the merged sequence is then `segment_index + t` (a fractional key
        sorting it correctly between the segment's two endpoints, and
        correctly relative to other stops on the same segment), and its
        along-shape distance is `segment_start_distance + t *
        segment_length` (using the exact haversine segment length, not the
        planar approximation, which is only used to rank candidate
        segments).

        Deduplicating to `(real_shape_id, stop_id)` before this join matters:
        many *synthetic* `shape_id`s (one per distinct stop-sequence +
        travel-time bucket, see `StopTimes.generate_shape_ids`) commonly
        share the same underlying `real_shape_id` -- e.g. one bus route
        pattern with many travel-time variants. Joining per synthetic
        `shape_id` instead would repeat the identical stop-vs-segment
        geometry once per variant, multiplying the join size (and memory)
        by however many synthetic shapes share that real shape. The
        nearest-segment result depends only on the stop's own coordinates
        and which real shape it's mapped to, never on the synthetic
        `shape_id` or `stop_sequence`, so it's computed once per distinct
        pair and broadcast back to every synthetic shape/stop_sequence that
        needs it afterward.
        """
        real_shape_ids = groups_with_real_shape["real_shape_id"].unique().to_list()
        shape_points = (
            raw_shapes_lf.filter(pl.col("shape_id").is_in(real_shape_ids))
            .sort(["shape_id", "shape_pt_sequence"])
            .rename({"shape_id": "real_shape_id"})
        )

        segments = shape_points.with_columns(
            pl.col("shape_pt_lat").alias("seg_end_lat"),
            pl.col("shape_pt_lon").alias("seg_end_lon"),
            pl.col("shape_pt_sequence").alias("seg_end_sequence"),
        ).with_columns(
            pl.col("shape_pt_lat").shift(1).over("real_shape_id").alias("seg_start_lat"),
            pl.col("shape_pt_lon").shift(1).over("real_shape_id").alias("seg_start_lon"),
            pl.col("shape_pt_sequence").shift(1).over("real_shape_id").alias("seg_start_sequence"),
        ).drop_nulls(["seg_start_lat", "seg_start_lon"])

        segments = segments.with_columns(
            geo_polars.haversine_distance_m(
                "seg_start_lat", "seg_start_lon", "seg_end_lat", "seg_end_lon"
            ).alias("seg_length_m")
        ).with_row_index("segment_id").select(
            "real_shape_id", "segment_id", "seg_start_lat", "seg_start_lon",
            "seg_end_lat", "seg_end_lon", "seg_start_sequence", "seg_length_m",
        )

        all_stop_rows = stops.select(
            "shape_id", "real_shape_id", "stop_id", "stop_sequence", "stop_lat", "stop_lon"
        )
        distinct_stops = all_stop_rows.select(
            "real_shape_id", "stop_id", "stop_lat", "stop_lon"
        ).unique(["real_shape_id", "stop_id"])

        stops_with_segments = distinct_stops.join(segments, on="real_shape_id", how="inner")

        # Local planar (equirectangular) projection of the stop onto each
        # candidate segment -- only used to pick the *nearest* segment; the
        # final along-shape distance uses the exact haversine segment length.
        cos_lat = (pl.col("seg_start_lat") * (math.pi / 180)).cos()
        dx = (pl.col("seg_end_lon") - pl.col("seg_start_lon")) * cos_lat
        dy = pl.col("seg_end_lat") - pl.col("seg_start_lat")
        px = (pl.col("stop_lon") - pl.col("seg_start_lon")) * cos_lat
        py = pl.col("stop_lat") - pl.col("seg_start_lat")
        seg_len_sq = (dx ** 2 + dy ** 2)
        raw_t = pl.when(seg_len_sq > 0).then((px * dx + py * dy) / seg_len_sq).otherwise(0.0)
        t = raw_t.clip(0.0, 1.0)
        perp_x = px - t * dx
        perp_y = py - t * dy
        perp_dist_deg = (perp_x ** 2 + perp_y ** 2).sqrt()

        stops_with_segments = stops_with_segments.with_columns(
            t.alias("t"), perp_dist_deg.alias("perp_dist_deg")
        )

        # `sort(...).group_by(...).agg(pl.all().first())` alone does not
        # reliably keep that sort order through a lazy, parallel group-by
        # aggregation -- on a stop with two (near-)tied nearest segments,
        # which one "wins" as first() could vary between runs, silently
        # changing the stop's inserted position (and everything downstream
        # of it: bearings, direction_id, direction_conflict) on identical
        # input. Filtering to the true minimum first, then breaking any
        # remaining tie deterministically by `segment_id` via an explicit
        # sort + `maintain_order=True` group_by, removes that dependence on
        # incidental execution order.
        min_perp_dist = pl.col("perp_dist_deg").min().over(["real_shape_id", "stop_id"])
        best_segment = (
            stops_with_segments.filter(pl.col("perp_dist_deg") == min_perp_dist)
            .sort(["real_shape_id", "stop_id", "segment_id"])
            .group_by(["real_shape_id", "stop_id"], maintain_order=True)
            .agg(pl.all().first())
        )

        best_segment = best_segment.with_columns(
            (pl.col("seg_start_sequence") + pl.col("t")).alias("shape_pt_sequence"),
            (pl.col("t") * pl.col("seg_length_m")).alias("dist_from_segment_start"),
            (
                pl.col("seg_start_lat") + pl.col("t") * (pl.col("seg_end_lat") - pl.col("seg_start_lat"))
            ).alias("shape_pt_lat"),
            (
                pl.col("seg_start_lon") + pl.col("t") * (pl.col("seg_end_lon") - pl.col("seg_start_lon"))
            ).alias("shape_pt_lon"),
        ).select("real_shape_id", "stop_id", "shape_pt_sequence", "shape_pt_lat", "shape_pt_lon")

        # Broadcast the once-computed nearest-segment position back out to
        # every synthetic `shape_id`/`stop_sequence` that shares this
        # `(real_shape_id, stop_id)` pair.
        return all_stop_rows.select("shape_id", "real_shape_id", "stop_id", "stop_sequence").join(
            best_segment, on=["real_shape_id", "stop_id"], how="inner"
        ).select(
            "shape_id", "stop_id", "stop_sequence", "shape_pt_sequence", "shape_pt_lat", "shape_pt_lon"
        )

    def _generate_shape_dist_traveled_column(self, shapes):
        shapes = shapes.with_columns(
                pl.col("shape_pt_lat").cast(float,strict=False),
                pl.col("shape_pt_lon").cast(float,strict=False),
        ).drop_nulls(["shape_pt_lat","shape_pt_lon"]).filter(
            pl.col("shape_pt_lat").is_finite() &
            pl.col("shape_pt_lon").is_finite()
        )

        # Cumulative haversine distance per shape_id, in EPSG:4326 directly
        # (no UTM reprojection) -- accurate globally regardless of how large
        # an area a feed's shapes span.
        shapes = shapes.sort("shape_id", "shape_pt_sequence").with_columns(
            geo_polars.haversine_distance_m(
                pl.col("shape_pt_lat").shift(1).over("shape_id"),
                pl.col("shape_pt_lon").shift(1).over("shape_id"),
                "shape_pt_lat",
                "shape_pt_lon",
            ).fill_null(0.0).alias("dist_from_prev")
        )

        shapes = shapes.with_columns(
            pl.col("dist_from_prev")
            .cum_sum()
            .over("shape_id")
            .alias("shape_dist_traveled")
        )

        total_distances = shapes.group_by("shape_id").agg(
            pl.col("dist_from_prev").sum().alias("shape_total_distance")
        )

        shapes = shapes.join(total_distances, on="shape_id", how="left").drop(
            ["dist_from_prev"]
        )

        return shapes
