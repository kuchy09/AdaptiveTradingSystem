from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from agents.market import MarketIntelligenceAgent, TechnicalAgent
from agents.news import NewsAgent
from agents.risk import RiskAgent
from core.contracts import AgentReport
from core.decision import DecisionEngine
from core.orchestrator import DecisionOrchestrator
from infrastructure.analysis.indicators import add_indicators
from infrastructure.analysis.regime import classify_regime
from infrastructure.analysis.structure import confirmed_swings, latest_levels
from infrastructure.backtesting.engine import run_next_bar_backtest
from infrastructure.backtesting.paper import PaperLedger
from infrastructure.execution.safety import ExecutionDisabledError, ExecutionGateway, calculate_position_size, validate_stop
from infrastructure.learning.monitor import PerformanceMonitor
from infrastructure.modeling.evaluation import future_direction_labels, select_features_training_only, walk_forward_splits
from infrastructure.modeling.registry import ModelRegistry


def candles(n=100):
    time = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    close = 100 + np.arange(n) * 0.15 + np.sin(np.arange(n) / 2) * 0.7
    return pd.DataFrame({
        "time": time, "open": close - 0.1, "high": close + 0.5,
        "low": close - 0.5, "close": close,
        "tick_volume": 100, "spread": 2, "real_volume": 0,
    })


def report(agent, signal="LONG", confidence=0.7, *, timestamp=None, veto=False):
    return AgentReport(
        agent, "XAUUSD", "H1", timestamp or datetime.now(timezone.utc),
        signal, confidence, "test evidence", veto=veto,
    )


def test_indicators_have_warmup_and_utc_timestamps():
    result = add_indicators(candles(80))
    assert str(result.time.dt.tz) == "UTC"
    assert result.ema_slow.iloc[:25].isna().all()
    assert result.atr.iloc[:13].isna().all()
    assert result.atr.iloc[-1] > 0


def test_analysis_rejects_invalid_ohlc():
    frame = candles(40)
    frame.loc[10, "high"] = 1
    with pytest.raises(ValueError, match="OHLC"):
        add_indicators(frame)


def test_swings_are_timestamped_when_confirmed_not_when_pivoted():
    frame = candles(60)
    swings = confirmed_swings(frame, left=2, right=2)
    assert not swings.empty
    assert (swings.confirmed_at > swings.pivot_at).all()
    levels = latest_levels(swings, as_of=frame.time.iloc[-1])
    assert set(levels) == {"support", "resistance"}


def test_regime_classification_emits_known_and_transition_states():
    result = classify_regime(candles(100))
    assert set(result.regime.unique()).issubset({"UNKNOWN", "RANGE", "TREND_UP", "TREND_DOWN", "TRANSITION"})
    assert result.regime.iloc[-1] != "UNKNOWN"


def test_technical_and_market_agents_emit_contract_reports():
    assert TechnicalAgent().analyze(candles(), timeframe="H1").agent_id == "technical"
    market = MarketIntelligenceAgent().analyze(candles(), timeframe="H1")
    assert market.agent_id == "market_intelligence"
    assert market.signal in {"LONG", "SHORT", "FLAT"}


def test_news_agent_does_not_invent_sentiment():
    empty = NewsAgent().analyze([])
    assert empty.signal == "FLAT" and empty.confidence == 0
    populated = NewsAgent().analyze([{"headline": "Gold moves", "time": "2026-01-01T00:00:00Z"}])
    assert populated.signal == "FLAT" and populated.confidence == 0
    assert "sentiment_unavailable" in populated.evidence


def test_agent_report_contract_rejects_invalid_confidence_and_naive_time():
    with pytest.raises(ValueError, match="confidence"):
        report("technical", confidence=1.1)
    with pytest.raises(ValueError, match="timezone"):
        report("technical", timestamp=datetime(2026, 1, 1))


def test_decision_requires_risk_report():
    decision = DecisionEngine().decide([report("technical"), report("market_intelligence")], "XAUUSD")
    assert decision.action == "NO_TRADE"
    assert "risk report" in decision.rationale.lower()


def test_risk_veto_overrides_unanimous_directional_reports():
    reports = [report("technical"), report("market_intelligence"), report("risk", "FLAT", veto=True)]
    decision = DecisionEngine().decide(reports, "XAUUSD")
    assert decision.action == "NO_TRADE" and decision.risk_vetoed


def test_decision_requires_fresh_consensus_and_reports_average_confidence():
    risk = report("risk", "FLAT", confidence=0.8)
    reports = [report("technical", confidence=0.6), report("market_intelligence", confidence=0.8), risk]
    decision = DecisionEngine().decide(reports, "XAUUSD")
    assert decision.action == "LONG"
    assert decision.confidence == pytest.approx(0.7)
    stale = report("technical", timestamp=datetime.now(timezone.utc) - timedelta(hours=1))
    no_trade = DecisionEngine().decide([stale, reports[1], risk], "XAUUSD")
    assert no_trade.action == "NO_TRADE"


def test_risk_agent_vetoes_wide_spread_and_excess_drawdown():
    result = RiskAgent().review([], equity=80, peak_equity=100, spread=3, atr=5)
    assert result.veto and "drawdown_limit" in result.evidence
    result = RiskAgent().review([], equity=100, peak_equity=100, spread=3, atr=5)
    assert result.veto and "spread_too_wide" in result.evidence


def test_orchestrator_keeps_deterministic_action_when_explainer_fails():
    class BrokenExplainer:
        def explain(self, *_args):
            raise RuntimeError("offline")

    reports = [report("technical"), report("market_intelligence"), report("risk", "FLAT", confidence=0.8)]
    result = DecisionOrchestrator(explainer=BrokenExplainer()).evaluate(reports, "XAUUSD")
    assert result["decision"].action == "LONG"
    assert result["explanation"] is None
    assert result["explanation_error"] == "RuntimeError"


def test_walk_forward_splits_do_not_train_on_test_rows():
    splits = walk_forward_splits(30, min_train_size=10, test_size=5)
    assert len(splits) == 4
    for train, test in splits:
        assert train.stop <= test.start
        assert test.stop > test.start


def test_future_labels_leave_unobserved_tail_unknown():
    labels = future_direction_labels(pd.Series([1.0, 2.0, 1.0, 3.0]), horizon=1)
    assert labels.iloc[:3].notna().all()
    assert pd.isna(labels.iloc[-1])


def test_feature_selection_uses_only_passed_training_rows():
    x = pd.DataFrame({"useful": [0, 0, 0, 1, 1, 1], "noise": [1, 0, 1, 0, 1, 0]})
    y = pd.Series([0, 0, 0, 1, 1, 1])
    assert select_features_training_only(x, y, 1) == ["useful"]


def test_model_registry_blocks_unapproved_or_failed_promotion(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.json")
    registry.register_candidate(version="v1", model_type="xgb", dataset_fingerprint="abc",
                                features=["ema", "atr"], training_period=("2025-01", "2025-12"),
                                validation_metrics={"accuracy": 0.6}, validation_passed=False)
    with pytest.raises(PermissionError):
        registry.promote("v1")
    with pytest.raises(ValueError, match="validation"):
        registry.promote("v1", approved=True)


def test_model_registry_promotes_only_approved_passing_candidate(tmp_path):
    registry = ModelRegistry(tmp_path / "registry.json")
    registry.register_candidate(version="v1", model_type="hmm", dataset_fingerprint="abc",
                                features=["return"], training_period=("2025-01", "2025-12"),
                                validation_metrics={"score": 1.0}, validation_passed=True)
    assert registry.promote("v1", approved=True)["status"] == "active"


def test_backtest_enters_next_bar_and_includes_costs():
    frame = candles(5)
    result = run_next_bar_backtest(frame, [1, 0, 0, 0, 0], spread=0.2, slippage=0.1, commission_per_unit=0.05)
    assert len(result.trades) == 1
    assert result.trades.iloc[0].entry_time == frame.time.iloc[1]
    assert result.trades.iloc[0].exit_time == frame.time.iloc[2]
    assert result.trades.iloc[0].cost == pytest.approx(0.5)


def test_backtest_rejects_misaligned_signals():
    with pytest.raises(ValueError, match="align"):
        run_next_bar_backtest(candles(5), [1, 0])


def test_paper_ledger_records_simulation_without_broker(tmp_path):
    ledger = PaperLedger(tmp_path / "paper.jsonl")
    ledger.append({"action": "NO_TRADE"}, simulated_price=2500)
    assert '"simulated_price": 2500' in (tmp_path / "paper.jsonl").read_text()


def test_performance_monitor_flags_degradation_after_minimum_samples():
    monitor = PerformanceMonitor(window=10, min_samples=5, min_accuracy=0.6)
    for _ in range(5):
        monitor.record(prediction=1, actual=-1)
    assert monitor.summary()["degraded"] is True


def test_execution_primitives_fail_closed_and_size_risk_only():
    assert validate_stop("LONG", 100, 95)
    assert not validate_stop("LONG", 100, 101)
    lots = calculate_position_size(equity=10_000, risk_fraction=0.01, entry=100,
                                   stop=95, contract_size=100, volume_step=0.01,
                                   volume_min=0.01, volume_max=50)
    assert lots == pytest.approx(0.2)
    with pytest.raises(ExecutionDisabledError):
        ExecutionGateway().submit({"action": "LONG"})
