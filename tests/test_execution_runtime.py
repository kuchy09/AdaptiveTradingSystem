from datetime import timedelta
import time
from types import SimpleNamespace

import pytest

from agents._base import make_report
from core.decision import DecisionEngine
from core.orchestrator import DecisionOrchestrator
from core.trading_runtime import TradingRuntime
from infrastructure.backtesting.paper import PaperLedger
from infrastructure.execution.safety import (
    DemoExecutionConfig, ExecutionDisabledError, ExecutionGateway,
)


class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    SYMBOL_TRADE_EXECUTION_MARKET = 2
    SYMBOL_FILLING_FOK = 1
    SYMBOL_FILLING_IOC = 2
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_DONE_PARTIAL = 10010

    def __init__(self, *, mode=0, check=0, send=10009):
        self.account_mode, self.check_code, self.send_code = mode, check, send
        self.sent = []

    def terminal_info(self):
        return SimpleNamespace(connected=True, trade_allowed=True)

    def account_info(self):
        return SimpleNamespace(trade_mode=self.account_mode, equity=10000, margin_free=9000, margin_level=1000)

    def symbol_select(self, *_):
        return True

    def symbol_info(self, _):
        return SimpleNamespace(point=.01, trade_stops_level=1, trade_contract_size=100,
                               volume_step=.01, volume_min=.01, volume_max=10,
                               trade_exemode=2, filling_mode=3)

    def symbol_info_tick(self, _):
        return SimpleNamespace(bid=2000.00, ask=2000.10, time=time.time())

    def order_check(self, _):
        return SimpleNamespace(retcode=self.check_code)

    def order_send(self, request):
        self.sent.append(request)
        return SimpleNamespace(retcode=self.send_code, order=123, deal=456)


def test_gateway_is_disabled_by_default():
    with pytest.raises(ExecutionDisabledError):
        ExecutionGateway().submit({"action": "LONG"})


def test_demo_gateway_prechecks_sizes_and_journals(tmp_path):
    api = FakeMT5()
    gateway = ExecutionGateway(
        DemoExecutionConfig(enabled=True, operator_approved=True, emergency_stop=False),
        api=api, journal_path=tmp_path / "orders.sqlite3",
    )
    result = gateway.submit({"action": "LONG", "instrument": "XAUUSD"},
                            plan={"risk_fraction": .005, "stop": 1999.0, "target": 2002.0,
                                  "risk_context": {"peak_equity": 10000, "daily_start_equity": 10000,
                                                   "open_risk_fraction": 0}},
                            atr=2.0, idempotency_key="decision-1")
    assert result["status"] == "ACCEPTED"
    assert len(api.sent) == 1
    with pytest.raises(ExecutionDisabledError, match="Duplicate"):
        gateway.submit({"action": "LONG", "instrument": "XAUUSD"},
                       plan={"risk_fraction": .005, "stop": 1999.0, "target": 2002.0,
                             "risk_context": {"peak_equity": 10000, "daily_start_equity": 10000,
                                              "open_risk_fraction": 0}},
                       atr=2.0, idempotency_key="decision-1")
    assert len(api.sent) == 1


def test_demo_gateway_keeps_order_comment_within_mt5_limit(tmp_path):
    api = FakeMT5()
    gateway = ExecutionGateway(
        DemoExecutionConfig(enabled=True, operator_approved=True, emergency_stop=False),
        api=api, journal_path=tmp_path / "orders.sqlite3",
    )
    gateway.submit(
        {"action": "SHORT", "instrument": "XAUUSD"},
        plan={"risk_fraction": .005, "stop": 2001.0, "target": 1998.0,
              "risk_context": {"peak_equity": 10000, "daily_start_equity": 10000,
                               "open_risk_fraction": 0}},
        atr=2.0,
        idempotency_key="execution-smoke:XAUUSD:M1:2026-12-08T18:00:00Z",
    )
    comment = api.sent[0]["comment"]
    assert len(comment) == 27
    assert comment.isascii() and comment.isalnum()


def test_gateway_refuses_live_account_and_failed_precheck(tmp_path):
    config = DemoExecutionConfig(enabled=True, operator_approved=True, emergency_stop=False)
    args = dict(plan={"risk_fraction": .005, "stop": 1999.0, "target": 2002.0,
                      "risk_context": {"peak_equity": 10000, "daily_start_equity": 10000,
                                       "open_risk_fraction": 0}},
                atr=2.0, idempotency_key="attempt")
    with pytest.raises(ExecutionDisabledError, match="demo account"):
        ExecutionGateway(config, api=FakeMT5(mode=1), journal_path=tmp_path / "live.sqlite3").submit(
            {"action": "LONG", "instrument": "XAUUSD"}, **args)
    with pytest.raises(ExecutionDisabledError, match="precheck"):
        ExecutionGateway(config, api=FakeMT5(check=10016), journal_path=tmp_path / "check.sqlite3").submit(
            {"action": "LONG", "instrument": "XAUUSD"}, **args)


def test_runtime_paper_route_only_after_executive_consensus(tmp_path):
    now = make_report("technical", "XAUUSD", "M5", "LONG", .9, "trend", timestamp=None).timestamp
    reports = [
        make_report("technical", "XAUUSD", "M5", "LONG", .9, "trend", timestamp=now),
        make_report("scalping", "XAUUSD", "M5", "LONG", .9, "setup", timestamp=now),
        make_report("risk", "XAUUSD", "M5", "FLAT", .8, "risk passed", timestamp=now),
    ]
    runtime = TradingRuntime(paper_ledger=PaperLedger(tmp_path / "paper.jsonl"))
    result = runtime.process(reports, instrument="XAUUSD", timeframe="M5", mode="paper",
                             simulated_price=2000.0, now=now + timedelta(seconds=1))
    assert result["decision"].action == "LONG"
    assert result["execution"]["status"] == "PAPER_RECORDED"


def test_runtime_does_not_route_no_trade_or_allow_live_mode(tmp_path):
    now = make_report("risk", "XAUUSD", "M5", "FLAT", .8, "risk passed").timestamp
    runtime = TradingRuntime(paper_ledger=PaperLedger(tmp_path / "paper.jsonl"))
    result = runtime.process([make_report("risk", "XAUUSD", "M5", "FLAT", .8, "risk passed", timestamp=now)],
                             instrument="XAUUSD", timeframe="M5", now=now)
    assert result["decision"].action == "NO_TRADE"
    assert result["execution"]["status"] == "NOT_ROUTED"
    with pytest.raises(ValueError, match="mode"):
        runtime.process([], instrument="XAUUSD", timeframe="M5", mode="live")


def test_runtime_routes_scalping_only_consensus_when_configured_for_single_agent():
    now = make_report("risk", "XAUUSD", "M1", "FLAT", .8, "risk passed").timestamp

    class RecordingGateway:
        def __init__(self):
            self.decision = None

        def submit(self, decision, **_kwargs):
            self.decision = decision
            return {"status": "ACCEPTED"}

    gateway = RecordingGateway()
    runtime = TradingRuntime(
        orchestrator=DecisionOrchestrator(DecisionEngine(min_supporting_agents=1)),
        execution_gateway=gateway,
    )
    reports = [
        make_report("scalping", "XAUUSD", "M1", "SHORT", .56, "validated setup", timestamp=now),
        make_report("risk", "XAUUSD", "M1", "FLAT", .8, "risk passed", timestamp=now),
    ]
    result = runtime.process(
        reports, instrument="XAUUSD", timeframe="M1", mode="demo",
        plan={"risk_fraction": .0025}, atr=1.0, idempotency_key="scalp-demo", now=now,
    )
    assert result["decision"].action == "SHORT"
    assert result["execution"]["status"] == "ACCEPTED"
    assert gateway.decision["action"] == "SHORT"
