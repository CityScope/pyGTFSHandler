"""Stop coordinates and route names."""
import polars as pl
import pandas as pd
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only
    from ...feed import Feed






def _stop_coords_table(self: 'Feed', stop_column: str) -> pl.LazyFrame:
    """One row of coordinates and name per stop or parent station."""
    if 'stop_name' in self.stops.lf.collect_schema().names():
        stops_lf = (
            self.stops.lf.select(["stop_id", "parent_station", "stop_lat", "stop_lon", "stop_name"])
        ) 
        if 'parent_station' == stop_column:
                stops_lf = (
                    stops_lf
                    .with_columns(
                        pl.when(pl.col("parent_station") == pl.col('stop_id'))
                        .then(pl.col('stop_name'))
                        .otherwise(pl.lit(None))
                        .alias('_stop_name')
                    )
                    .with_columns(
                        pl.when(pl.col("_stop_name").is_null().over("parent_station").all())
                        .then(pl.col("stop_name"))
                        .otherwise(pl.col("_stop_name"))
                        .alias("stop_name")
                    ).drop("_stop_name")
                    .with_columns([
                        pl.col("stop_lat").mean().over("parent_station").alias("stop_lat"),
                        pl.col("stop_lon").mean().over("parent_station").alias("stop_lon"),
                        pl.col("stop_name").min().over("parent_station").alias("stop_name"),
                    ])
                    .drop("stop_id")
                )
        else:
            stops_lf = stops_lf.drop("parent_station")

        stops_lf = stops_lf.unique(stop_column)
    else:
        stops_lf = (
            self.stops.lf.select([stop_column, "stop_lat", "stop_lon"])
        )
        if 'parent_station' == stop_column:
            stops_lf = (
                stops_lf
                .with_columns([
                    pl.col("stop_lat").mean().over(stop_column).alias("stop_lat"),
                    pl.col("stop_lon").mean().over(stop_column).alias("stop_lon"),
                    pl.lit(None).alias("stop_name")
                ])
            )
        stops_lf = stops_lf.unique(stop_column)

    stops_lf = stops_lf.with_columns(
        pl.when(pl.col("stop_name").is_null())
        .then(pl.col(stop_column).str.replace(r"_file_\d+$", ""))
        .otherwise(
            pl.col("stop_name")
        )
        .alias("stop_name")
    )
    return stops_lf


def _join_edge_coords(lf: pl.LazyFrame, stops_lf: pl.LazyFrame, stop_column: str) -> pl.LazyFrame:
    """Add both end names and the edge WKT line."""
    if 'edge_linestring' in lf.collect_schema().names():
        lf = lf.drop('edge_linestring')
    if 'stop_name_A' in lf.collect_schema().names():
        lf = lf.drop('stop_name_A')
    if 'stop_name_B' in lf.collect_schema().names():
        lf = lf.drop('stop_name_B')

    lf = lf.join(stops_lf.rename({stop_column:stop_column+"_A"}),on=stop_column+"_A",how='left')
    lf = lf.rename({"stop_lat":"stop_lat_A","stop_lon":"stop_lon_A","stop_name":"stop_name_A"})
    lf = lf.join(stops_lf.rename({stop_column:stop_column+"_B"}),on=stop_column+"_B",how='left')
    lf = lf.rename({"stop_lat":"stop_lat_B","stop_lon":"stop_lon_B","stop_name":"stop_name_B"})
    lf = lf.with_columns(
        pl.concat_str([
            pl.lit("LINESTRING("),
            pl.col("stop_lon_A").cast(str), pl.lit(" "),
            pl.col("stop_lat_A").cast(str), pl.lit(", "),
            pl.col("stop_lon_B").cast(str), pl.lit(" "),
            pl.col("stop_lat_B").cast(str),
            pl.lit(")")
        ]).alias("edge_linestring")
    ).drop(["stop_lon_A","stop_lat_A","stop_lon_B","stop_lat_B"])
    return lf


def _join_route_names(routes_lf: pl.LazyFrame, lf: pl.LazyFrame) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Complete the route name columns and join them on ``route_id``."""
    if "route_short_name" not in routes_lf.collect_schema().names():
        routes_lf = routes_lf.with_columns(
            pl.lit(None).alias("route_short_name")
        )

    if "route_long_name" not in routes_lf.collect_schema().names():
        routes_lf = routes_lf.with_columns(
            pl.lit(None).alias("route_long_name")
        )

    if "route_name" not in routes_lf.collect_schema().names():
        routes_lf = routes_lf.with_columns(
            pl.lit(None).alias("route_name")
        )

    routes_lf = routes_lf.with_columns(
        pl.when(pl.col("route_short_name").is_not_null())
        .then(pl.col("route_short_name"))
        .when(pl.col("route_long_name").is_not_null())
        .then(pl.col("route_long_name"))
        .when(pl.col("route_name").is_not_null())
        .then(pl.col("route_name"))
        .otherwise(
            # remove '_file_<digits>' from route_id
            pl.col("route_id").str.replace(r"_file_\d+$", "")
        )
        .alias("route_name")
    )

    routes_lf = routes_lf.select(['route_id','route_short_name','route_long_name','route_name','route_type','route_type_text'])
    if 'route_id' in lf.collect_schema().names():
        if 'route_short_name' in lf.collect_schema().names():
            lf = lf.drop('route_short_name')
        if 'route_long_name' in lf.collect_schema().names():
            lf = lf.drop('route_long_name')
        if 'route_name' in lf.collect_schema().names():
            lf = lf.drop('route_name')
        if 'route_type' in lf.collect_schema().names():
            lf = lf.drop('route_type')
        if 'route_type_text' in lf.collect_schema().names():
            lf = lf.drop('route_type_text')

        lf = lf.join(routes_lf,on='route_id',how='left')
    return routes_lf, lf


def _collect_route_lists(lf: pl.LazyFrame, routes_lf: pl.LazyFrame) -> pl.LazyFrame:
    """Join names on exploded ``route_ids`` and group back into lists."""
    if 'route_short_names' in lf.collect_schema().names():
        lf = lf.drop('route_short_names')
    if 'route_long_names' in lf.collect_schema().names():
        lf = lf.drop('route_long_names')
    if 'route_names' in lf.collect_schema().names():
        lf = lf.drop('route_names')
    if 'route_types' in lf.collect_schema().names():
        lf = lf.drop('route_types')
    if 'route_type_texts' in lf.collect_schema().names():
        lf = lf.drop('route_type_texts')

    if routes_lf is not None:
        routes_lf = routes_lf.rename({
            'route_id':'route_ids',
            'route_short_name':'route_short_names',
            'route_long_name':'route_long_names',
            'route_name':'route_names',
            'route_type':'route_types',
            'route_type_text':'route_type_texts'
        })
        lf = lf.join(routes_lf,on='route_ids',how='left')

    lf = (
        lf.group_by("_row_number")
        .agg(
            pl.exclude(["route_short_names", "route_long_names", "route_names", "route_ids", "route_types", "route_type_texts"]).first(),
            pl.col("route_short_names").unique(),
            pl.col("route_long_names").unique(),
            pl.col("route_names").unique(),
            pl.col("route_ids").unique(),
            pl.col("route_types").unique(),
            pl.col("route_type_texts").unique(),
        )
        .drop("_row_number")
    )
    return lf


class _FeedAnalysisMixinLabelsMixin:
    """Stop coordinates and route names."""

    def add_stop_coords(self,df:pd.DataFrame|pl.DataFrame|pl.LazyFrame) -> pd.DataFrame|pl.DataFrame|pl.LazyFrame:
        """Joins `stop_lat`/`stop_lon` (and `stop_name`) onto a result DataFrame.

        Looks for a stop-identity column in `df` (checked in priority order:
        `stop_id`, `parent_station`, `stop_id_A`, `parent_station_A`, the
        last two being edge-result columns) and left-joins the matching
        coordinates from `self.stops`.

        Args:
            df: A pandas/polars DataFrame or polars LazyFrame produced by
                one of this class's `get_*_at_stops`/`get_*_at_edges`
                methods (or any frame containing one of the recognized
                stop-id columns).

        Returns:
            Same type as `df`, with stop coordinate columns added. Returned
            unchanged (with a warning) if no recognized stop-id column is
            found.
        """
        if isinstance(df,pd.DataFrame):
            lf = pl.from_pandas(df).lazy()
        elif isinstance(df,pl.DataFrame):
            lf = df.lazy()
        else:
            lf = df

        column_priority = ['stop_id','parent_station','stop_id_A','parent_station_A']
        stop_column = None 
        edges = False
        for c in column_priority:
            if c in lf.collect_schema().names():
                stop_column = c 
                if stop_column.endswith("_A"):
                    edges = True
                    stop_column = stop_column.removesuffix("_A")
                break 
        
        if stop_column is None:
            warnings.warn(f"The provided dataframe should have one of the following columns {column_priority}.")
            return df
        
        stops_lf = _stop_coords_table(self, stop_column)
        
        if edges:
            lf = _join_edge_coords(lf, stops_lf, stop_column)
        else:
            if 'stop_lat' in lf.collect_schema().names():
                lf = lf.drop('stop_lat')
            if 'stop_lon' in lf.collect_schema().names():
                lf = lf.drop('stop_lon')
            if 'stop_name' in lf.collect_schema().names():
                lf = lf.drop('stop_name')

            lf = lf.join(stops_lf,on=stop_column,how='left')

        if isinstance(df,pd.DataFrame):
            return lf.collect().to_pandas()
        elif isinstance(df,pl.DataFrame):
            return lf.collect()
        else:
            return lf.collect().lazy()


    def add_route_names(self,df:pd.DataFrame|pl.DataFrame|pl.LazyFrame) -> pd.DataFrame|pl.DataFrame|pl.LazyFrame:
        """Joins route names (e.g. `route_short_name`) onto a result DataFrame.

        Looks for `route_id` or `route_ids` (list column, from grouped
        results) in `df` and left-joins the matching name(s) from
        `self.routes`.

        Args:
            df: A pandas/polars DataFrame or polars LazyFrame containing a
                `route_id` or `route_ids` column.

        Returns:
            Same type as `df`, with route name column(s) added. Returned
            unchanged (with a warning) if neither `route_id` nor
            `route_ids` is present.
        """
        if isinstance(df,pd.DataFrame):
            lf = pl.from_pandas(df).lazy()
        elif isinstance(df,pl.DataFrame):
            lf = df.lazy()
        else:
            lf = df

        if ('route_id' not in lf.collect_schema().names()) and ('route_ids' not in lf.collect_schema().names()):
            warnings.warn(f"The provided dataframe should have the column 'route_id' or 'route_ids'")
            return df 
          
        if 'route_ids' in lf.collect_schema().names():
            lf = lf.with_row_index("_row_number")
            lf = lf.explode('route_ids')

        routes_lf = self.routes.lf
        if routes_lf is None: 
            lf = lf.with_columns(
                pl.lit(None).alias("route_short_name"),
                pl.lit(None).alias("route_long_name"),
                pl.lit(None).alias("route_name"),
                pl.lit(None).alias("route_type"),
                pl.lit(None).alias("route_type_text")
            )
        else:
            routes_lf, lf = _join_route_names(routes_lf, lf)
            
        if 'route_ids' in lf.collect_schema().names():
            lf = _collect_route_lists(lf, routes_lf)

        if isinstance(df,pd.DataFrame):
            return lf.collect().to_pandas()
        elif isinstance(df,pl.DataFrame):
            return lf.collect()
        else:
            return lf.collect().lazy()
