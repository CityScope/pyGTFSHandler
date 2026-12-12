"""Shapes: loading and reading the shapes of a feed."""
from pathlib import Path
from typing import List, Optional, Union
import geopandas as gpd
import polars as pl
from ...utils import gtfs_checker
from ...utils import io

from .direction import (
    _ShapesDirectionMixin,
)
from .generation import (
    _ShapesGenerationMixin,
)



TRIP_ROUND_TIME = 120


class Shapes(_ShapesGenerationMixin, _ShapesDirectionMixin):
    """
    Manage GTFS shapes.txt data using Polars LazyFrames.

    Attributes:
        lf (pl.LazyFrame): One row per point (real shape point or inserted
            stop) per synthetic `shape_id`, ordered by `shape_pt_sequence`,
            with cumulative `shape_dist_traveled`/`shape_total_distance`.
        stop_shapes (pl.LazyFrame): The subset of `lf` rows that are stops
            (i.e. `stop_id` is not null) -- what `Feed.build_lf` joins against.
            After `assign_direction_ids` runs (during `Feed` construction),
            this also carries `route_id`, a resolved `direction_id` (0/1,
            constant across every row of a given `shape_id`), and a boolean
            `direction_conflict` flag marking rows where the geometry
            actually disagreed with that shape's reported direction -- see
            that method.
        gdf (gpd.GeoDataFrame): One row per `shape_id`, with a LINESTRING (or
            POINT, if degenerate) geometry built from `lf`'s points.
    """
    def __init__(
        self,
        lf: Optional[pl.LazyFrame] = None,
        stop_shapes: Optional[pl.LazyFrame] = None,
        gdf: Optional[gpd.GeoDataFrame] = None,
    ) -> None:
        """Wraps already-loaded shape frames, or leaves them empty for `load` to fill in.

        Args:
            lf: Optional pre-loaded shape-points LazyFrame.
            stop_shapes: Optional pre-computed stop-subset LazyFrame (see
                the class docstring).
            gdf: Optional pre-built per-`shape_id` GeoDataFrame.
        """
        self.lf = lf
        self.stop_shapes = stop_shapes
        self.gdf = gdf

    def load(
        self,
        path: Union[str, Path, List[Union[str, Path]], None],
        trip_shape_ids_lf: pl.LazyFrame,
        stops_lf: pl.LazyFrame,
        check_files: bool = False,
        min_file_id: int = 0,
        collision_registry=None,
        aoi: Optional[Union[gpd.GeoDataFrame, "gpd.GeoSeries"]] = None,
    ) -> None:
        """Builds `self.lf`/`self.stop_shapes`/`self.gdf`.

        Args:
            path: GTFS directory/directories to look for `shapes.txt` in.
                `None` (or no `shapes.txt` found) means every group falls
                back to the straight-line-between-stops behavior.
            trip_shape_ids_lf: Output of `StopTimes.generate_shape_ids`,
                additionally carrying a `real_shape_id` column (see
                `Feed.load_shapes`) mapping each synthetic `shape_id` to the
                real `shape_id` its trips reference, if any.
            stops_lf: The feed's stops LazyFrame (`stop_id`, `stop_lat`, `stop_lon`).
            aoi: Optional Area of Interest (GeoDataFrame/GeoSeries), same
                object callers already pass into `Feed.load` for stop
                filtering. When given, raw `shapes.txt` polylines are
                pre-filtered by `aoi`'s bounding box (see `_read_shapes_file`)
                before any of the rest of this pipeline runs -- large
                national/regional feeds (e.g. a whole-country feed used for
                one city's study) commonly carry shapes that never come
                anywhere near the study area at all, and there's no reason
                to spend memory/time reading, joining, or interpolating
                their points. Whole shapes are kept or dropped based on
                whether *any* of their points fall in the bbox -- never
                cropped to individual in-bbox points -- so a shape's
                `shape_dist_traveled` stays a continuous, correct cumulative
                distance over its whole real length even where it dips
                outside the AOI and back in. `None` (default) skips this
                entirely, loading every shape unfiltered exactly as before.
        """
        raw_shapes_lf = self._read_shapes_file(
            path, check_files=check_files, min_file_id=min_file_id, collision_registry=collision_registry, aoi=aoi
        )

        self.lf = self._generate_shapes_file(stops_lf, trip_shape_ids_lf, raw_shapes_lf)
        self.lf = self.lf.collect().lazy()
        self.stop_shapes = self.lf.filter(pl.col("stop_id").is_not_null())
        self.stop_shapes = self._generate_shape_direction_column(self.stop_shapes)
        self.stop_shapes = self.stop_shapes.collect().lazy()
        self.gdf = self._get_shapes_gdf(self.lf)
        # `has_real_geometry`: whether this shape_id's points came from a
        # real shapes.txt polyline (possibly with stops inserted), vs a pure
        # straight-line-between-stops fallback (see `_generate_shapes_file`'s
        # docstring/`_real_geometry_shape_ids`). Callers that only want to
        # display genuine route geometry -- and, say, fall back to showing
        # just the stops rather than a straight line that never actually ran
        # -- can filter on this without re-deriving it.
        if self.gdf is not None and not self.gdf.empty:
            self.gdf["has_real_geometry"] = self.gdf["shape_id"].isin(self._real_geometry_shape_ids)

    def _read_shapes_file(
        self, path, check_files: bool = False, min_file_id: int=0, collision_registry=None,
        aoi: Optional[Union[gpd.GeoDataFrame, "gpd.GeoSeries"]] = None,
    ) -> Optional[pl.LazyFrame]:
        """Reads `shapes.txt` (if present) into a lazy `shape_id,
        shape_pt_sequence, shape_pt_lat, shape_pt_lon,
        shape_dist_traveled_orig` frame, or None if unavailable/empty.

        When `aoi` is given, drops entire `shape_id`s that have *no* point
        inside `aoi`'s bounding box -- a cheap, purely-polars pre-filter
        (`shape_pt_lat`/`shape_pt_lon` vs. `aoi.total_bounds`, the same
        bbox convention `Stops.filter_by_aoi` uses) for large national/
        regional feeds whose shapes commonly extend far outside the actual
        study area. Kept shapes are returned with *every* one of their
        points intact -- never cropped to only the in-bbox points -- since
        a shape that exits and re-enters the bbox (e.g. a long regional
        route passing through the study area) still needs its full,
        continuous polyline for `shape_dist_traveled` to stay a correct
        cumulative distance over the whole real route, which downstream
        distance-based interpolation (see `_generate_shape_dist_traveled_
        column`, and `StopTimes._fix_null_times`) relies on.
        """
        if path is None:
            return None

        paths = [Path(path)] if isinstance(path, (str, Path)) else [Path(p) for p in path]

        shape_paths = []
        for p in paths:
            new_p = io.search_file(p, file="shapes.txt")
            if new_p is not None:
                shape_paths.append(new_p)
        if not shape_paths:
            return None

        schema_dict, _ = gtfs_checker.get_df_schema_dict("shapes.txt")
        shapes = io.read_csv_list(
            shape_paths, schema_overrides=schema_dict, check_files=check_files, min_file_id=min_file_id, collision_registry=collision_registry
        )
        if shapes is None:
            return None

        shapes = shapes.with_columns(
            pl.col("shape_pt_lat").cast(pl.Float64, strict=False),
            pl.col("shape_pt_lon").cast(pl.Float64, strict=False),
            pl.col("shape_pt_sequence").cast(pl.Float64, strict=False),
        ).drop_nulls(["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"]).filter(
            pl.col("shape_pt_lat").is_finite() & pl.col("shape_pt_lon").is_finite()
        )

        if shapes.select(pl.len()).collect().item() == 0:
            return None

        if aoi is not None:
            minx, miny, maxx, maxy = aoi.to_crs("EPSG:4326").total_bounds
            in_bbox_shape_ids = (
                shapes.filter(
                    pl.col("shape_pt_lon").is_between(minx, maxx)
                    & pl.col("shape_pt_lat").is_between(miny, maxy)
                )
                .select(pl.col("shape_id").unique())
            )
            shapes = shapes.join(in_bbox_shape_ids, on="shape_id", how="semi")

            if shapes.select(pl.len()).collect().item() == 0:
                return None

        columns = shapes.collect_schema().names()
        if "shape_dist_traveled" in columns:
            shapes = shapes.rename({"shape_dist_traveled": "shape_dist_traveled_orig"}).with_columns(
                pl.col("shape_dist_traveled_orig").cast(pl.Float64, strict=False)
            )
        else:
            shapes = shapes.with_columns(pl.lit(None, dtype=pl.Float64).alias("shape_dist_traveled_orig"))

        return shapes.select(
            "shape_id", "shape_pt_sequence", "shape_pt_lat", "shape_pt_lon", "shape_dist_traveled_orig"
        )

    def _get_shapes_gdf(self, shapes: pl.LazyFrame) -> gpd.GeoDataFrame:
        """
        Convert GTFS shapes.txt into a GeoDataFrame of LINESTRING geometries.
        """
        shapes = shapes.with_columns(
                pl.col("shape_pt_lat").cast(float,strict=False),
                pl.col("shape_pt_lon").cast(float,strict=False),
                pl.col("shape_pt_sequence").cast(float,strict=False),
        ).drop_nulls(["shape_pt_lat","shape_pt_lon","shape_pt_sequence"]).filter(
            pl.col("shape_pt_lat").is_finite() &
            pl.col("shape_pt_lon").is_finite()
        )

        grouped = (
            shapes.sort(["shape_id", "shape_pt_sequence"])
            .with_columns(
                (
                    pl.col("shape_pt_lon").cast(pl.Utf8)
                    + " "
                    + pl.col("shape_pt_lat").cast(pl.Utf8)
                ).alias("pt")
            )
            .group_by("shape_id")
            .agg(pl.col("pt").sort_by("shape_pt_sequence").alias("pt"))
            .filter(pl.col("pt").list.len() >= 1)
            .with_columns(
                (
                    pl.when(pl.col("pt").list.len() == 1)
                    .then(
                        pl.concat_str(
                            [pl.lit("POINT("), pl.col("pt").list.join(""), pl.lit(")")]
                        )
                    )
                    .otherwise(
                        pl.concat_str(
                            [
                                pl.lit("LINESTRING("),
                                pl.col("pt").list.join(", "),
                                pl.lit(")"),
                            ]
                        )
                    )
                ).alias("wkt")
            )
        )

        df = grouped.collect().to_pandas()
        df["geometry"] = gpd.GeoSeries.from_wkt(df["wkt"])
        return gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
