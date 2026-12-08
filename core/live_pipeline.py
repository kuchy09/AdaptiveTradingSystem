"""Build a complete timestamped agent-report bundle from live MT5 snapshots."""

from __future__ import annotations

from datetime import datetime, timezone

from agents import (MarketIntelligenceAgent, NewsSocialIntelligenceAgent,
                    PredictiveAgent, RiskAgent, ScalpingAgent,
                    StrategySelectionAgent, TechnicalAgent)
from agents._base import make_report
from core.decision import DecisionEngine
from core.orchestrator import DecisionOrchestrator
from infrastructure.feeds import configured_news_social_source
from infrastructure.feeds import BLSPublicDataSource, OfficialEconomicCalendarSource
from infrastructure.execution.portfolio_risk import MT5PortfolioRiskSource, RiskStateStore


class LiveAgentPipeline:
    """Run every project agent on completed MT5 candles and live account data.

    News/social input providers can be injected; otherwise public RSS and
    GDELT news are used, with X social added only when its token is configured. Portfolio
    A persistent ``risk_source`` supplies verified baselines and broker-derived
    open exposure by default. Untrusted or unresolved risk becomes an explicit veto.
    """

    TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4")

    def __init__(self, connector, *, news_source=None, predictive_model=None,
                 risk_source=None, technical=None, market=None, risk=None, strategy=None, scalping=None,
                 economic_calendar_source=None, economic_data_source=None,
                 risk_max_total_risk_fraction=0.03, decision_min_supporting_agents=2):
        self.connector = connector
        self.news_source = news_source if news_source is not None else configured_news_social_source()
        self.economic_calendar_source = economic_calendar_source or OfficialEconomicCalendarSource()
        self.economic_data_source = economic_data_source or BLSPublicDataSource()
        self.predictive_model = predictive_model
        self.risk_source = risk_source or MT5PortfolioRiskSource(connector, RiskStateStore())
        self.technical = technical or TechnicalAgent()
        self.market = market or MarketIntelligenceAgent()
        self.risk = risk or RiskAgent()
        self.risk_max_total_risk_fraction = risk_max_total_risk_fraction
        self.strategy = strategy or StrategySelectionAgent()
        self.scalping = scalping or ScalpingAgent()
        self.news = NewsSocialIntelligenceAgent()
        self.predictive = PredictiveAgent()
        self.orchestrator = DecisionOrchestrator(
            DecisionEngine(min_supporting_agents=decision_min_supporting_agents),
        )

    def run_once(self, *, instrument="XAUUSD", timeframes=None, risk_state=None,
                 now=None, candle_count=500):
        supplied_now = now
        timeframes = tuple(timeframes or self.TIMEFRAMES)
        if not timeframes or any(tf not in self.TIMEFRAMES for tf in timeframes):
            raise ValueError("Unsupported or empty live timeframe selection")
        if not self.connector.connected:
            self.connector.connect()
        account = self.connector.get_account_status()
        tick = self.connector.get_tick(instrument)
        # MT5 timestamps quotes when its terminal processes the request. Capture
        # the comparison time immediately afterward so a valid subsecond-newer
        # quote is not mislabeled as coming from the future.
        now = supplied_now or datetime.now(timezone.utc)
        if risk_state is None and self.risk_source is not None:
            risk_state = self.risk_source.snapshot(now=now)
        required = {"peak_equity", "daily_start_equity", "open_risk_fraction", "trusted"}
        if not isinstance(risk_state, dict) or required - risk_state.keys():
            raise ValueError("Risk state must include verified peak/daily equity, open risk, and trusted status")
        if abs((now.astimezone(timezone.utc) - tick["time"]).total_seconds()) > 30:
            raise RuntimeError("MT5 quote is stale; live report generation aborted")
        news_items = self.news_source.fetch(instrument)
        economic_calendar = self.economic_calendar_source.fetch()
        economic_data = self.economic_data_source.fetch()
        frames = {tf: self.connector.get_candles(instrument, timeframe=tf, count=candle_count, start_pos=1)
                  for tf in timeframes}
        reports = []
        per_timeframe = {}
        decisions = {}
        for tf, candles in frames.items():
            technical = self.technical.analyze(candles, instrument, tf, now=now)
            market = self.market.analyze(candles, instrument, tf, now=now)
            atr = self._evidence_number(market, "atr")
            if atr is None:
                # Market agent represents missing ATR as an evidence label; fail closed.
                risk_report = self.risk.review(
                    reports=(), instrument=instrument, timeframe=tf, equity=account["equity"],
                    peak_equity=risk_state["peak_equity"], spread=tick["spread"], atr=0,
                    daily_start_equity=risk_state["daily_start_equity"],
                    open_risk_fraction=risk_state["open_risk_fraction"],
                    max_total_risk_fraction=self.risk_max_total_risk_fraction,
                    free_margin=account["margin_free"],
                    account_snapshot_time=now, market_snapshot_time=tick["time"], now=now)
            else:
                risk_report = self.risk.review(
                    reports=(), instrument=instrument, timeframe=tf, equity=account["equity"],
                    peak_equity=risk_state["peak_equity"], spread=tick["spread"], atr=atr,
                    daily_start_equity=risk_state["daily_start_equity"],
                    open_risk_fraction=risk_state["open_risk_fraction"],
                    max_total_risk_fraction=self.risk_max_total_risk_fraction,
                    free_margin=account["margin_free"],
                    margin_level=account.get("margin_level", 0), account_snapshot_time=now,
                    market_snapshot_time=tick["time"], now=now)
            interval_minutes = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}[tf]
            last_bar_time = candles.iloc[-1]["time"].to_pydatetime()
            bar_age = (now.astimezone(timezone.utc) - last_bar_time.astimezone(timezone.utc)).total_seconds()
            if bar_age < 0 or bar_age > interval_minutes * 60 * 3:
                risk_report = make_report("risk", instrument, tf, "FLAT", 1.0,
                                          "Risk veto: latest completed bar is stale or future-dated.",
                                          evidence=("stale_live_candle_history",), veto=True, timestamp=now)
            if not risk_state["trusted"] or risk_state.get("unresolved_positions", 0) > 0:
                risk_report = make_report(
                    "risk", instrument, tf, "FLAT", 1.0,
                    "Risk veto: portfolio baseline or open-position risk is unresolved.",
                    evidence=("untrusted_portfolio_baseline" if not risk_state["trusted"] else "unresolved_open_position_risk",),
                    veto=True, timestamp=now)
            news = self.news.analyze(news_items, instrument, tf, now=now)
            predictive = self._predict(candles, instrument, tf, now=now)
            selected = self.strategy.select(
                instrument=instrument, timeframe=tf, market_report=market,
                technical_report=technical, predictive_report=predictive,
                risk_report=risk_report, now=now)
            items = [technical, market, news, predictive, risk_report, selected]
            if tf in self.scalping.timeframes:
                items.append(self.scalping.analyze(
                    candles, instrument=instrument, timeframe=tf,
                    market_report=market, technical_report=technical,
                    risk_report=risk_report, predictive_report=predictive, now=now))
            per_timeframe[tf] = items
            reports.extend(items)
            decisions[tf] = self.orchestrator.evaluate(items, instrument, now=now, timeframe=tf)["decision"]
        return {"instrument": instrument, "timestamp": now, "account": account,
                "risk_state": risk_state,
                "tick": tick, "reports_by_timeframe": per_timeframe, "reports": reports,
                "decisions": decisions, "economic_calendar": economic_calendar,
                "economic_data": economic_data}

    def run_and_route(self, runtime, *, instrument="XAUUSD", timeframes=None,
                      risk_state=None, mode="paper", plans=None, simulated_prices=None,
                      now=None, candle_count=500):
        """Run the whole agent bundle, then route each timeframe's decision.

        Paper is the default. Demo mode still requires an armed demo gateway,
        and each timeframe needs its own explicit protective plan.
        """
        bundle = self.run_once(instrument=instrument, timeframes=timeframes,
                               risk_state=risk_state, now=now, candle_count=candle_count)
        plans, simulated_prices = plans or {}, simulated_prices or {}
        routed = {}
        for timeframe, reports in bundle["reports_by_timeframe"].items():
            market_report = next(report for report in reports if report.agent_id == "market_intelligence")
            atr = self._evidence_number(market_report, "atr")
            routed[timeframe] = runtime.process(
                reports, instrument=instrument, timeframe=timeframe, mode=mode,
                plan=plans.get(timeframe), simulated_price=simulated_prices.get(timeframe),
                atr=atr, idempotency_key=f"{instrument}:{timeframe}:{bundle['timestamp'].isoformat()}",
                now=bundle["timestamp"],
            )
        bundle["routes"] = routed
        return bundle

    def _predict(self, candles, instrument, timeframe, *, now=None):
        if self.predictive_model is None:
            return self.predictive.analyze_prediction(instrument=instrument, timeframe=timeframe, now=now)
        if "model_path" not in self.predictive_model:
            model = self.predictive_model.get(timeframe)
            if model is None:
                return self.predictive.analyze_prediction(
                    instrument=instrument, timeframe=timeframe, now=now,
                )
        else:
            model = self.predictive_model
        return self.predictive.predict_latest(
            candles, model_path=model["model_path"],
            metadata_path=model["metadata_path"],
            instrument=instrument, timeframe=timeframe, now=now)

    @staticmethod
    def _evidence_number(report, key):
        prefix = key + "="
        for item in report.evidence:
            if item.startswith(prefix):
                try:
                    value = float(item[len(prefix):])
                    return value if value > 0 else None
                except ValueError:
                    return None
        return None
