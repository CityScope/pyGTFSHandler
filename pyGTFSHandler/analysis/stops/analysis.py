"""FeedAnalysisMixin: stop analysis of a feed."""

from .headway import (
    _FeedAnalysisMixinHeadwayMixin,
)
from .intensity import (
    _FeedAnalysisMixinIntensityMixin,
)
from .labels import (
    _FeedAnalysisMixinLabelsMixin,
)
from .speed import (
    _FeedAnalysisMixinSpeedMixin,
)



SECS_PER_DAY: int = 86400


class FeedAnalysisMixin(_FeedAnalysisMixinIntensityMixin, _FeedAnalysisMixinHeadwayMixin, _FeedAnalysisMixinSpeedMixin, _FeedAnalysisMixinLabelsMixin):
    """Mixin providing Feed.get_service_intensity_in_date_range/get_headway_at_stops/get_speed_at_stops/get_headway_at_edges/get_speed_at_edges/add_stop_coords/add_route_names."""
