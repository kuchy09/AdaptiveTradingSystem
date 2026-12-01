"""Connect agent reports to the executive decision and safe execution routes."""

from __future__ import annotations

from core.contracts import AgentReport
from core.orchestrator import DecisionOrchestrator


class TradingRuntime:
    """Paper-first runtime; demo routing is explicit and gateway-gated."""

    def __init__(self, *, orchestrator=None, paper_ledger=None, execution_gateway=None):
        self.orchestrator = orchestrator or DecisionOrchestrator()
        self.paper_ledger = paper_ledger
        self.execution_gateway = execution_gateway

    def process(self, reports, *, instrument, timeframe, mode="paper", plan=None,
                simulated_price=None, atr=None, idempotency_key=None, now=None):
        if mode not in {"paper", "demo"}:
            raise ValueError("mode must be 'paper' or 'demo'; live execution is unsupported")
        reports = list(reports)
        if any(not isinstance(report, AgentReport) for report in reports):
            raise ValueError("Trading runtime accepts only validated AgentReport objects")
        result = self.orchestrator.evaluate(reports, instrument, now=now, timeframe=timeframe)
        decision = result["decision"]
        execution = {"status": "NOT_ROUTED", "reason": "executive decision is NO_TRADE"}
        if decision.action == "NO_TRADE":
            result["execution"] = execution
            return result
        if mode == "paper":
            if self.paper_ledger is None:
                execution = {"status": "NOT_ROUTED", "reason": "paper ledger is not configured"}
            elif simulated_price is None:
                execution = {"status": "NOT_ROUTED", "reason": "paper route requires an explicit simulated price"}
            else:
                row = self.paper_ledger.append(decision.to_dict(), simulated_price=simulated_price,
                                               reason=decision.rationale)
                execution = {"status": "PAPER_RECORDED", "record": row}
        elif mode == "demo":
            if self.execution_gateway is None:
                raise ValueError("Demo mode selected without an execution gateway")
            execution = self.execution_gateway.submit(decision.to_dict(), plan=plan,
                                                      idempotency_key=idempotency_key, atr=atr,
                                                      reports=reports)
        else:
            raise ValueError("mode must be 'paper' or 'demo'; live execution is unsupported")
        result["execution"] = execution
        return result
