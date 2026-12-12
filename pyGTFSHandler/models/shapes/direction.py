"""Direction ids from shape geometry."""
import warnings
from typing import Dict, List, Optional
import polars as pl

from .bearings import (
    _reconcile_fwd_bwd,
    _widest_gap_split,
)




class _ShapesDirectionMixin:
    """Direction ids of the trips of a route, from the geometry of the shapes."""

    def assign_direction_ids(
        self, trip_shape_ids_lf: pl.LazyFrame, trips_lf: pl.LazyFrame, stops_lf: Optional[pl.LazyFrame] = None,
        method: str = "both",
    ) -> pl.LazyFrame:
        """Integrates a globally-reconciled `direction_id` into `self.stop_shapes`.

        See the module docstring's "Direction assignment pipeline" section
        for how this fits together with `_assign_direction_ids_for_route`
        and the module-level bearing helpers. In short: adds a `route_id`,
        a resolved `direction_id` (0/1), and a boolean `direction_conflict`
        flag directly onto `self.stop_shapes`, on top of the raw
        `shape_direction`/`shape_direction_backwards` bearings already
        there.

        Bearings are gathered and split per `(route_id, parent_station)`,
        not per raw `stop_id` (falling back to `stop_id` itself when
        `stops_lf` isn't given or a stop has no `parent_station`): a
        station's separate platform `stop_id`s (e.g. paired platforms on
        either side of a road) are where GTFS actually records distinct
        rows, but splitting each platform's handful of shapes independently
        starves the widest-gap computation of the corroborating shapes its
        sibling platform sees, right where it matters most -- multi-route
        interchanges. Pooling by station gives every shape passing through
        it, on any of its platforms, a say in that station's split.

        Per-station local clustering (`_widest_gap_split`) only ever
        produces labels that are meaningful *at that one station*; a route
        whose shapes branch (e.g. one trip pattern continuing straight,
        another turning off) can trivially get inconsistent 0/1 numbering
        between stations if each is labelled independently.
        `_assign_direction_ids_for_route` reconciles that per `route_id` --
        see its docstring for the full algorithm.

        A `shape_id` shared by more than one `route_id` (uncommon, but
        possible) gets one row per `(shape_id, stop_id, route_id)` here,
        since direction is inherently a per-route concept -- so
        `self.stop_shapes` may end up with more rows than before for such
        shapes.

        Args:
            trip_shape_ids_lf: Output of `StopTimes.generate_shape_ids`,
                mapping each synthetic `shape_id` to its member `trip_ids`.
            trips_lf: The feed's trips LazyFrame, at least `trip_id` and
                `route_id` columns.
            stops_lf: The feed's stops LazyFrame (`stop_id`,
                `parent_station`), used to pool bearings by station rather
                than by raw `stop_id`. When omitted, every stop is treated
                as its own station.
            method: `"both"`, `"forward"`, or `"backward"` -- passed
                through to `_reconcile_fwd_bwd` for every bearing pair;
                see its docstring for what each does.

        Returns:
            `self.stop_shapes` with `route_id`, `direction_id`, and
            `direction_conflict` columns added -- also stored back onto
            `self.stop_shapes` as a side effect.
        """
        shape_route_map = (
            trip_shape_ids_lf.select(["shape_id", "trip_ids"])
            .explode("trip_ids")
            .rename({"trip_ids": "trip_id"})
            .join(trips_lf.select(["trip_id", "route_id"]), on="trip_id", how="left")
            .select(["shape_id", "route_id"])
            .unique()
            .drop_nulls()
            .collect()
        )

        stop_shapes_df = self.stop_shapes.collect()

        base = stop_shapes_df.select(
            ["shape_id", "stop_id", "stop_sequence", "shape_direction", "shape_direction_backwards"]
        )

        if stops_lf is not None and stop_shapes_df.height > 0:
            parent_by_stop = stops_lf.select(["stop_id", "parent_station"]).collect()
            base = base.join(parent_by_stop, on="stop_id", how="left").with_columns(
                pl.col("parent_station").fill_null(pl.col("stop_id")).alias("station")
            ).drop("parent_station")
        else:
            base = base.with_columns(pl.col("stop_id").alias("station"))

        if stop_shapes_df.height == 0 or shape_route_map.height == 0:
            self.stop_shapes = stop_shapes_df.with_columns(
                pl.lit(None, dtype=pl.Utf8).alias("route_id"),
                pl.lit(None, dtype=pl.Int32).alias("direction_id"),
                pl.lit(False, dtype=pl.Boolean).alias("direction_conflict"),
            ).lazy()
            return self.stop_shapes

        base = base.join(shape_route_map, on="shape_id", how="inner")
        if base.height == 0:
            self.stop_shapes = stop_shapes_df.with_columns(
                pl.lit(None, dtype=pl.Utf8).alias("route_id"),
                pl.lit(None, dtype=pl.Int32).alias("direction_id"),
                pl.lit(False, dtype=pl.Boolean).alias("direction_conflict"),
            ).lazy()
            return self.stop_shapes

        result_frames = [
            self._assign_direction_ids_for_route(route_df, method=method)
            for _, route_df in base.group_by("route_id", maintain_order=True)
        ]
        directions = pl.concat(result_frames, how="vertical_relaxed")
        self._warn_about_direction_conflict(directions)

        # Left join: shapes that matched no route (shouldn't normally
        # happen, but e.g. a trip with no route_id) keep their original
        # single row, with nulls/False for the new columns.
        self.stop_shapes = (
            stop_shapes_df.join(
                directions.select(
                    ["shape_id", "stop_id", "stop_sequence", "route_id", "direction_id", "direction_conflict"]
                ),
                on=["shape_id", "stop_id", "stop_sequence"],
                how="left",
            )
            .with_columns(pl.col("direction_conflict").fill_null(False))
            .lazy()
        )
        return self.stop_shapes

    def _assign_direction_ids_for_route(self, route_df: pl.DataFrame, method: str = "both") -> pl.DataFrame:
        """Reconciles per-station local direction bins into one route-wide `direction_id`.

        Implements the anchor + ascending-support-order reconciliation
        described in `assign_direction_ids`, for the shapes of a single
        `route_id`. Grouped by `station` (`parent_station`, falling back to
        `stop_id`) throughout, not raw `stop_id` -- see that method's
        docstring for why.

        Concretely, in order:

        1. **Gather bearings, excluding each shape's own first and last
           station.** For every `(station, shape_id)` pair, `_reconcile_
           fwd_bwd` turns that row's raw `shape_direction`/`shape_
           direction_backwards` into a forward/backward-forced-180
           antipodal pair (see that function). A shape's own *first* and
           *last* station in its sequence are skipped here entirely --
           there is no real "direction of travel" through a point where the
           vehicle starts or terminates, so whichever lone reading exists
           there (only one of forward/backward is even computable at a true
           endpoint) is unreliable signal, and letting it into the pool
           would let a degenerate reading distort that station's split for
           every *other* shape serving it too. `bearings_by_station
           [station][shape_id]` ends up holding every shape's antipodal
           pair at every station it passes *through*, never at one it
           starts or ends at. A station that happens to be *only* ever an
           endpoint (for every shape that serves it -- typically a genuine
           route terminus) naturally ends up with zero or few contributing
           shapes here, which is exactly why step 3 below never needs a
           separate "is this an endpoint" check of its own: a pure terminus
           already can't out-compete a real through-station on shape count.

        2. **Split each station locally.** `_widest_gap_split` clusters
           each station's pooled bearings into two local bins, 0 and 1 --
           meaningful only *at that one station*; nothing ties "0" at one
           station to "0" at another yet.

        3. **Pick an anchor.** Reconciling those independent local bins
           into one consistent, route-wide numbering starts from a single
           reference station: the one with the most distinct `shape_id`s
           surviving step 1's endpoint exclusion -- the most corroborated,
           and therefore most reliable, split.

        4. **Walk every other station in ascending order of distinct
           `shape_id` count** (fewest first), deciding at each one whether
           to keep its local 0/1 labels as-is or flip them -- whichever
           agrees with more already-resolved shape_ids there -- then
           recording that (possibly flipped) label as each shape's
           first-seen, canonical `direction_id`.

        5. **Force disagreements to the local majority.** Any
           already-canonical shape_id whose local orientation at a station
           disagrees with its own established value is overwritten to the
           station majority's value there (not left at its own prior
           value) -- but *not* flagged yet; flagging is deferred to step 8,
           after step 7 has had a chance to revise this row further. This
           is the only way one `shape_id` ends up with rows of more than
           one `direction_id` value.

        6. **Back-fill each shape's excluded first/last station** with the
           most frequent `direction_id` among that shape's own other,
           already-resolved stations -- inherited, not compared against
           anything. (The first station is typically already resolved via
           some *other* shape that merely passes through it; only truly
           falls back to "no data at all" -- staying `None` -- when nothing
           else ever pins that station down either.)

        7. **Refine remaining disagreements by shared-edge corroboration.**
           A station forced to the majority in step 5 might share one of
           its own immediate edges -- the (previous_station, this_station)
           or (this_station, next_station) pair from that shape's own
           sequence -- with a *different* shape_id of this same route that
           wasn't itself forced to the majority there. Since that donor
           traverses the exact same physical edge, its direction_id there
           is direct evidence for what this station's direction_id actually
           is; take it. This can only ever change *which* value a
           still-disagreeing row holds, never whether it's flagged --
           that's decided once, globally, in step 8.

        8. **Collapse each shape to a single `direction_id`, flag by final
           self-consistency.** Only now, with every row's value settled
           (steps 5-7 done revising them), is each shape_id's "true" value
           decided: its majority `direction_id` across *all* of its own
           rows (including the step 7-revised ones). Every row of that
           shape_id is then set to that one majority value -- so a single
           `shape_id` never ends up with rows of more than one
           `direction_id` in the output, whatever steps 5-7 computed along
           the way -- and `direction_conflict` is set `True` on exactly the
           rows where the settled (pre-collapse) value disagreed with that
           majority, i.e. where the geometry genuinely couldn't be
           reconciled into the shape's single reported direction. This is
           deliberately a single, final, holistic pass over each shape's
           own settled values -- not an incremental flag/unflag threaded
           through steps 5 and 7 -- so a row's flag reflects whether it's
           *actually* still inconsistent with that shape's own data,
           regardless of which step last touched its value. A row that
           step 7 revises to agree with the shape's own majority elsewhere
           is correctly never flagged; a row step 7 leaves disagreeing (as
           here, where the donor's value doesn't happen to match the
           shape's own majority) is correctly still flagged -- and is
           still reported with the shape's majority `direction_id`, not
           the disagreeing one, since a single shape can only sensibly
           report one direction. The disagreeing (pre-collapse) value
           itself isn't lost: since `direction_id` is always binary (0/1),
           a flagged row's actual local reading is simply `1 -
           direction_id` -- which is what `maps.conflict_map` shows.

        Args:
            route_df: All `stop_shapes` rows for a single `route_id`, with
                at least `shape_id`, `station`, `stop_sequence`,
                `shape_direction`, and `shape_direction_backwards` columns
                (the `station` column is `parent_station`, falling back to
                `stop_id`, as prepared by `assign_direction_ids`).
            method: `"both"`, `"forward"`, or `"backward"` -- passed
                through to `_reconcile_fwd_bwd` (step 1's raw bearing
                inputs) for every `(station, shape_id)` pair.

        Returns:
            `route_df` with `direction_id` (nullable `Int32`) and
            `direction_conflict` (`Boolean`) columns added, one row per
            input row. `direction_id` is `None` for every row when no
            station in this route had a computable bearing at all (e.g.
            every shape here is a single, degenerate point); otherwise
            it's constant across every row of a given `shape_id` -- see
            step 8.
        """
        # See step 1 above.
        first_seq_by_shape: Dict[str, int] = {}
        last_seq_by_shape: Dict[str, int] = {}
        for shape_id, sub_shape in route_df.group_by("shape_id", maintain_order=True):
            shape_id = shape_id[0] if isinstance(shape_id, tuple) else shape_id
            first_seq_by_shape[shape_id] = sub_shape["stop_sequence"].min()
            last_seq_by_shape[shape_id] = sub_shape["stop_sequence"].max()

        bearings_by_station: Dict[str, Dict[str, List[float]]] = {}
        for station, sub in route_df.group_by("station", maintain_order=True):
            station = station[0] if isinstance(station, tuple) else station
            # Sorted by stop_sequence (rather than left as whatever row
            # order `route_df` -- itself downstream of a hash join with no
            # guaranteed row order -- happens to have) so that a shape
            # visiting this station more than once (e.g. a loop route
            # passing the same stop on the way out and back) resolves the
            # `shape_angles[shape_id] = ...` overwrite below deterministically
            # (last-by-stop_sequence wins), instead of incidentally to
            # upstream join/thread ordering.
            sub = sub.sort("stop_sequence")
            shape_angles: Dict[str, List[float]] = {}
            for shape_id, seq, fwd, bwd in zip(
                sub["shape_id"], sub["stop_sequence"], sub["shape_direction"], sub["shape_direction_backwards"]
            ):
                if seq == first_seq_by_shape.get(shape_id) or seq == last_seq_by_shape.get(shape_id):
                    continue
                angles = _reconcile_fwd_bwd(fwd, bwd, method=method)
                if angles:
                    shape_angles[shape_id] = angles
            if shape_angles:
                bearings_by_station[station] = shape_angles

        if not bearings_by_station:
            # No station in this route had a computable bearing (e.g. every
            # shape here is a single, degenerate point) -- nothing to assign.
            return route_df.with_columns(
                pl.lit(None, dtype=pl.Int32).alias("direction_id"),
                pl.lit(False, dtype=pl.Boolean).alias("direction_conflict"),
            )

        local_bins = {station: _widest_gap_split(bearings) for station, bearings in bearings_by_station.items()}
        n_shapes_by_station = {station: len(bearings) for station, bearings in bearings_by_station.items()}

        anchor_station = max(n_shapes_by_station, key=lambda s: (n_shapes_by_station[s], s))
        other_stations = sorted(
            (s for s in bearings_by_station if s != anchor_station),
            key=lambda s: (n_shapes_by_station[s], s),
        )

        canonical: Dict[str, int] = dict(local_bins[anchor_station])
        row_direction: Dict[tuple, int] = {
            (anchor_station, shape_id): direction_id for shape_id, direction_id in canonical.items()
        }
        # {(station, shape_id)} rows step 5 forced to the local majority
        # against that shape's own established value -- candidates for
        # step 7's donor lookup, and for step 8's final flagging (unless
        # step 7 revises them back into agreement first). Not the final
        # `direction_conflict` output; see step 8.
        forced_rows: set = set()

        for station in other_stations:
            bins = local_bins[station]
            known = {shape_id: canonical[shape_id] for shape_id in bins if shape_id in canonical}

            if known:
                agree_identity = sum(1 for shape_id, gid in known.items() if bins[shape_id] == gid)
                agree_flip = sum(1 for shape_id, gid in known.items() if (1 - bins[shape_id]) == gid)
                flip = agree_flip > agree_identity
            else:
                flip = False

            oriented = {shape_id: (1 - b if flip else b) for shape_id, b in bins.items()}

            for shape_id, oriented_bin in oriented.items():
                if shape_id in canonical:
                    if oriented_bin == canonical[shape_id]:
                        row_direction[(station, shape_id)] = canonical[shape_id]
                    else:
                        # Disagreement with this shape's own established
                        # value: the row is forced to the station majority
                        # (not the shape's own preference). Not flagged
                        # here -- see step 8.
                        row_direction[(station, shape_id)] = oriented_bin
                        forced_rows.add((station, shape_id))
                else:
                    canonical[shape_id] = oriented_bin
                    row_direction[(station, shape_id)] = oriented_bin

        # Back-fill each shape's excluded first/last station (step 6) with
        # the most frequent direction_id among that shape's own other,
        # already-resolved stations -- not flagged as an issue, since it
        # was never compared against anything, just inherited. The first
        # station is filled in before the last one so that, for a 2-station
        # shape, the last station's back-fill can see the first station's
        # freshly-inherited value too (rather than finding no data at all
        # for either).
        endpoint_stations_by_shape: Dict[str, List[str]] = {}
        for shape_id, sub_shape in route_df.group_by("shape_id", maintain_order=True):
            shape_id = shape_id[0] if isinstance(shape_id, tuple) else shape_id
            first_row = sub_shape.filter(pl.col("stop_sequence") == first_seq_by_shape[shape_id])
            last_row = sub_shape.filter(pl.col("stop_sequence") == last_seq_by_shape[shape_id])
            endpoint_stations_by_shape[shape_id] = [first_row["station"][0], last_row["station"][0]]

        for shape_id, (first_station, last_station) in endpoint_stations_by_shape.items():
            for endpoint_station in (first_station, last_station):
                if (endpoint_station, shape_id) in row_direction:
                    continue  # e.g. a single-station shape: first == last
                values = [
                    direction_id
                    for (station, sid), direction_id in row_direction.items()
                    if sid == shape_id
                ]
                if values:
                    mode = 0 if values.count(0) >= values.count(1) else 1
                    row_direction[(endpoint_station, shape_id)] = mode

        # Last resolution pass: a still-flagged station might share one of
        # its own immediate edges -- the (previous_station, this_station)
        # or (this_station, next_station) pair from this shape's own
        # sequence -- with a *different* shape_id of this same route that
        # isn't itself flagged there. Since that donor shape traverses the
        # exact same physical edge, its direction_id at this station is
        # direct evidence for what this station's direction_id actually is
        # -- take it, and un-flag this row.
        shape_station_seq: Dict[str, List[str]] = {}
        for shape_id, sub_shape in route_df.group_by("shape_id", maintain_order=True):
            shape_id = shape_id[0] if isinstance(shape_id, tuple) else shape_id
            shape_station_seq[shape_id] = sub_shape.sort("stop_sequence")["station"].to_list()

        def _adjacent_edges(seq: List[str], station: str) -> set:
            idx = seq.index(station)
            edges = set()
            if idx > 0:
                edges.add((seq[idx - 1], station))
            if idx < len(seq) - 1:
                edges.add((station, seq[idx + 1]))
            return edges

        for station, shape_id in sorted(forced_rows):
            seq = shape_station_seq.get(shape_id)
            if not seq or station not in seq:
                continue
            target_edges = _adjacent_edges(seq, station)
            if not target_edges:
                continue

            donor_direction = None
            # Sorted by shape_id (rather than dict/insertion order, which
            # traces back to `route_df`'s row order -- not guaranteed
            # stable across runs of polars' multi-threaded lazy execution)
            # so that when more than one shape_id could donate here, which
            # one wins is a deterministic, reproducible choice rather than
            # incidental to unrelated upstream ordering.
            for donor_shape_id in sorted(shape_station_seq):
                donor_seq = shape_station_seq[donor_shape_id]
                if donor_shape_id == shape_id:
                    continue
                if (station, donor_shape_id) in forced_rows:
                    continue
                if (station, donor_shape_id) not in row_direction:
                    continue
                if station not in donor_seq:
                    continue
                if target_edges & _adjacent_edges(donor_seq, station):
                    donor_direction = row_direction[(station, donor_shape_id)]
                    break

            if donor_direction is not None:
                row_direction[(station, shape_id)] = donor_direction

        # Step 8 (see docstring): each shape's majority direction_id across
        # all of its own settled rows is its one "true" value -- flag
        # exactly the rows that disagreed with it, then collapse every row
        # of that shape_id to the majority, so `direction_id` is always
        # constant per shape_id in the output.
        values_by_shape: Dict[str, List[int]] = {}
        for (_station, shape_id), direction_id in row_direction.items():
            values_by_shape.setdefault(shape_id, []).append(direction_id)

        majority_by_shape = {
            shape_id: (0 if values.count(0) >= values.count(1) else 1)
            for shape_id, values in values_by_shape.items()
        }

        issue_rows = {
            (station, shape_id)
            for (station, shape_id), direction_id in row_direction.items()
            if direction_id != majority_by_shape[shape_id]
        }

        direction_id_col = []
        issues_col = []
        for row in route_df.iter_rows(named=True):
            key = (row["station"], row["shape_id"])
            if key in row_direction:
                # Report the shape's own majority everywhere, not the
                # (possibly disagreeing) per-row value steps 5-7 settled
                # on -- see step 8's docstring for why, and for how to
                # recover the disagreeing reading at a flagged row.
                direction_id_col.append(majority_by_shape[row["shape_id"]])
            else:
                direction_id_col.append(None)
            issues_col.append(key in issue_rows)

        return route_df.with_columns(
            pl.Series("direction_id", direction_id_col, dtype=pl.Int32),
            pl.Series("direction_conflict", issues_col, dtype=pl.Boolean),
        )

    def _warn_about_direction_conflict(self, directions: pl.DataFrame) -> None:
        """Emits a feed-wide summary `RuntimeWarning` about unresolved `direction_id` conflicts.

        Counts how many distinct shape_ids have at least one
        `direction_conflict=True` row -- a stop where the geometry
        genuinely disagreed with that shape's single reported
        `direction_id` (a real branching ambiguity
        `_assign_direction_ids_for_route` couldn't fully reconcile away --
        see its step 8) -- and at how many distinct stops that happened,
        both as absolute counts and as a percentage of all shape_ids/
        stop_ids actually processed. No-ops (emits nothing) when
        `directions` is empty or has no flagged rows.

        Args:
            directions: The concatenated per-route output of
                `_assign_direction_ids_for_route`, with `direction_id`/
                `direction_conflict` already populated.

        Returns:
            None. Emits a `RuntimeWarning` (via `warnings.warn`) as a side
            effect when at least one row is flagged.
        """
        if directions.height == 0:
            return

        total_shape_ids = directions["shape_id"].n_unique()
        total_stop_ids = directions["stop_id"].n_unique()

        issue_rows = directions.filter(pl.col("direction_conflict"))
        if issue_rows.height == 0:
            return

        n_stops_with_issues = issue_rows["stop_id"].n_unique()
        n_shape_ids_with_issues = issue_rows["shape_id"].n_unique()
        shape_pct = (100.0 * n_shape_ids_with_issues / total_shape_ids) if total_shape_ids else 0.0
        stop_pct = (100.0 * n_stops_with_issues / total_stop_ids) if total_stop_ids else 0.0

        warnings.warn(
            f"direction_id assignment: {n_shape_ids_with_issues} of {total_shape_ids} "
            f"shape_ids ({shape_pct:.1f}%) had at least one stop where the geometry "
            f"disagreed with their reported direction_id (direction_conflict=True), "
            f"across {n_stops_with_issues} of {total_stop_ids} stop(s) ({stop_pct:.1f}%).",
            RuntimeWarning,
        )
