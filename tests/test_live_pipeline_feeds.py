from datetime import datetime, timezone

import pandas as pd

from core.live_pipeline import LiveAgentPipeline
from infrastructure.feeds import news_social
from infrastructure.feeds.news_social import (CombinedNewsSocialSource, FeedError,
                                                FMPNewsSource, XRecentSearchSource)


def test_fmp_and_x_payloads_normalize_to_news_agent_contract(monkeypatch):
    monkeypatch.setattr(news_social, "_get_json", lambda *_a, **_k: [
        {"title": "Gold rises", "text": "Bullion gains", "publishedDate": "2026-12-01 10:00:00",
         "publisher": "Wire", "url": "https://example.test/1"}
    ])
    news = FMPNewsSource(api_key="dummy").fetch()
    assert news[0]["source_type"] == "news"
    assert datetime.fromisoformat(news[0]["published_at"]).tzinfo is not None

    monkeypatch.setattr(news_social, "_get_json", lambda *_a, **_k: {"data": [
        {"id": "2", "text": "Gold buyers gain", "created_at": "2026-12-01T10:00:00Z"}
    ]})
    social = XRecentSearchSource(bearer_token="dummy").fetch()
    assert social[0]["source_type"] == "social"
    assert social[0]["source"] == "X"


def test_combined_source_fails_when_a_required_feed_is_missing():
    class Feed:
        def __init__(self, fail): self.fail = fail
        def fetch(self, instrument):
            if self.fail: raise FeedError("credential missing")
            return [{"instrument": instrument}]
    source = CombinedNewsSocialSource(Feed(False), Feed(True))
    try:
        source.fetch()
    except FeedError as exc:
        assert "Required news/social" in str(exc)
    else:
        raise AssertionError("missing social feed should fail closed")


class FakeLiveConnector:
    connected = True

    def __init__(self, candles, now):
        self.candles, self.now = candles, now

    def get_account_status(self):
        return {"equity": 10000, "margin_free": 9000, "margin_level": 1000}

    def get_tick(self, _):
        return {"bid": 2000, "ask": 2000.1, "spread": .1, "time": self.now}

    def get_candles(self, *_a, **_k):
        timeframe = _k.get("timeframe", "M5")
        interval = {"M1": 1, "M5": 5}.get(timeframe, 5)
        frame = self.candles.copy()
        end = self.now.replace(tzinfo=None) - pd.Timedelta(minutes=interval)
        frame["time"] = pd.date_range(end=end, periods=len(frame), freq=f"{interval}min").tz_localize("UTC")
        return frame


class FakeNews:
    def fetch(self, instrument):
        return [{"source_type": "news", "source": "Test", "published_at": datetime.now(timezone.utc).isoformat(),
                 "headline": "Gold rises", "instrument": instrument}]


def test_live_pipeline_runs_all_agent_roles_on_live_snapshot():
    now = datetime.now(timezone.utc)
    index = pd.date_range(end=now.replace(tzinfo=None) - pd.Timedelta(minutes=5), periods=120, freq="5min")
    close = pd.Series(range(1900, 2020), dtype=float)
    candles = pd.DataFrame({"time": index.tz_localize("UTC"), "open": close, "high": close + 2,
                            "low": close - 2, "close": close + 1, "tick_volume": 1,
                            "spread": 1, "real_volume": 1})
    pipeline = LiveAgentPipeline(FakeLiveConnector(candles, now), news_source=FakeNews())
    output = pipeline.run_once(timeframes=("M5",), now=now,
                               risk_state={"peak_equity": 10000, "daily_start_equity": 10000,
                                           "open_risk_fraction": 0, "trusted": True})
    ids = {report.agent_id for report in output["reports"]}
    assert {"technical", "market_intelligence", "news_social", "predictive", "risk",
            "strategy_selection", "scalping"} <= ids
    assert output["decisions"]["M5"].action in {"LONG", "SHORT", "NO_TRADE"}

    m1_output = pipeline.run_once(timeframes=("M1",), now=now,
                                  risk_state={"peak_equity": 10000, "daily_start_equity": 10000,
                                              "open_risk_fraction": 0, "trusted": True})
    assert any(report.agent_id == "scalping" and report.timeframe == "M1"
               for report in m1_output["reports_by_timeframe"]["M1"])
