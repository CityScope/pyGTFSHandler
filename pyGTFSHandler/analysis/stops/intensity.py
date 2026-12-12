"""Service intensity."""
from datetime import datetime, date
from typing import Optional
import polars as pl






class _FeedAnalysisMixinIntensityMixin:
    """Service intensity in a date range."""

    def _service_intensity_in_date_range(self,gtfs_lf,route_types,date_df):
        gtfs_lf = gtfs_lf.filter(pl.col("isin_aoi"))
        if route_types is not None:
            gtfs_lf = self._filter_by_route_type(gtfs_lf, route_types=route_types)

        if self.stop_times.frequencies is None:
            gtfs_lf = gtfs_lf.unique(
                ["service_id", "stop_id", "departure_time"]
            ).select("trip_id", "service_id", "n_trips")
        else:
            gtfs_lf = gtfs_lf.unique(
                ["service_id", "stop_id", "departure_time", "start_time", "end_time"]
            ).select("trip_id", "service_id", "n_trips")

        # Count the number of trips associated with each service_id.
        stop_time_counts_df: pl.DataFrame = (
            gtfs_lf.group_by("service_id")
            .agg(pl.col("n_trips").sum().alias("num_stop_times"))
            .collect()
        )

        # Explode the date_df so each row is a (date, service_id) pair.
        exploded: pl.DataFrame = date_df.explode("service_ids").rename(
            {"service_ids": "service_id"}
        )

        # Join the daily services with their trip counts.
        joined: pl.DataFrame = exploded.join(
            stop_time_counts_df, on="service_id", how="left"
        )
        joined = joined.with_columns(pl.col("num_stop_times").fill_null(0))

        # Group by date to sum up the trip counts for total daily intensity.
        total_by_date: pl.DataFrame = joined.group_by("date").agg(
            pl.col("weekday").first(),
            pl.col("num_stop_times").sum().alias("service_intensity"),
        )

        return total_by_date
    

    def get_service_intensity_in_date_range(
        self,
        start_date: Optional[datetime | date] = None,
        end_date: Optional[datetime | date] = None,
        date_type: Optional[str | list[str]] = None,
        route_types: Optional[str | int | list[str] | list[int]] = None,
        by_feed:bool=False
    ) -> pl.DataFrame:
        """
        Calculates the number of scheduled stop times per date within a given date range.

        This provides a measure of how much service is running each day.

        Args:
            start_date (Optional[datetime]): Start of the date range to analyze.
                                              If None, uses the earliest date in the feed.
            end_date (Optional[datetime]): End of the date range to analyze.
                                            If None, uses the latest date in the feed.

        Returns:
            pl.DataFrame: A DataFrame with columns ['date', 'weekday', 'service_intensity'], where
                          `service_intensity` is the total count of stop-time events.
        """
        # Get all active services for each day in the date range.
        date_df: pl.DataFrame = self.calendar.get_services_in_date_range(
            start_date,
            end_date,
            date_type=date_type,
            lon=self.stops.mean_lon,
            lat=self.stops.mean_lat,
        )

        if by_feed:
            ids = (
                self.lf
                .select(["file_id", "gtfs_name"])
                .unique("file_id")
                .collect()
            )
            total_by_date = []
            for id, name in ids.iter_rows():
                gtfs_lf = self.lf.filter(pl.col("file_id") == id)
                result = self._service_intensity_in_date_range(gtfs_lf,route_types,date_df)
                result = result.with_columns(
                    pl.lit(id).alias("file_id"),
                    pl.lit(name).alias("gtfs_name"),
                )
                total_by_date.append(result)

            total_by_date = pl.concat(total_by_date)
        else:
            gtfs_lf = self.lf
            total_by_date = self._service_intensity_in_date_range(gtfs_lf,route_types,date_df)


        total_by_date = self.calendar.add_holidays_and_weekends(
            total_by_date, lon=self.stops.mean_lon, lat=self.stops.mean_lat
        )

        return total_by_date.sort("date")
