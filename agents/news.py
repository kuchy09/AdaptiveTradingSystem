"""News agent boundary; it never invents sentiment for unanalysed headlines."""

from agents._base import make_report


class NewsAgent:
    agent_id = "news"

    def analyze(self, articles=(), instrument="XAUUSD", timeframe="H1"):
        count = len(articles)
        if count == 0:
            return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0, "No timestamped news articles were supplied.", evidence=("news_input_empty",))
        return make_report(
            self.agent_id, instrument, timeframe, "FLAT", 0.0,
            "Articles are available but require a configured, validated sentiment analyser.",
            evidence=(f"article_count={count}", "sentiment_unavailable"),
        )
