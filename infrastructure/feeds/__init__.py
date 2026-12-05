"""External live input adapters and their project defaults."""

from infrastructure.feeds.news_social import (
    CombinedNewsSocialSource,
    FMPNewsSource,
    GDELTNewsSource,
    MultiSourceNewsSocialSource,
    RSSNewsSource,
    XRecentSearchSource,
)
from infrastructure.feeds.economic_calendar import OfficialEconomicCalendarSource
from infrastructure.feeds.economic_data import BLSPublicDataSource


def configured_news_social_source():
    """Build the required news/social sources using local environment config.

    Public RSS headlines and GDELT news need no account or API key. The X
    social source remains optional and is only attached when its token exists.
    Available sources remain usable when another endpoint is temporarily down.
    No network request happens here.
    """
    rss = RSSNewsSource()
    gdelt = GDELTNewsSource()
    x_source = XRecentSearchSource()
    if x_source.bearer_token:
        return MultiSourceNewsSocialSource(rss, gdelt, x_source)
    return MultiSourceNewsSocialSource(rss, gdelt)


__all__ = [
    "CombinedNewsSocialSource",
    "BLSPublicDataSource",
    "FMPNewsSource",
    "GDELTNewsSource",
    "MultiSourceNewsSocialSource",
    "OfficialEconomicCalendarSource",
    "RSSNewsSource",
    "XRecentSearchSource",
    "configured_news_social_source",
]
