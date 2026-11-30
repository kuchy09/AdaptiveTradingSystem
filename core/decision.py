"""Deterministic consensus with a mandatory risk gate and explicit no-trade."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

from core.contracts import AgentReport, Decision, utc_now


class DecisionEngine:
    def __init__(self, min_confidence: float = 0.55, min_supporting_agents: int = 2, max_report_age_seconds: int = 600):
        if not 0 <= min_confidence <= 1 or min_supporting_agents < 1 or max_report_age_seconds < 1:
            raise ValueError("Invalid decision thresholds")
        self.min_confidence = min_confidence
        self.min_supporting_agents = min_supporting_agents
        self.max_report_age_seconds = max_report_age_seconds

    def decide(self, reports: list[AgentReport], instrument: str, now: datetime | None = None) -> Decision:
        now = now or utc_now()
        risk_reports = [r for r in reports if r.agent_id == "risk"]
        if not risk_reports:
            return self._no_trade(instrument, now, "No risk report supplied.")
        if any(not r.is_fresh(now, self.max_report_age_seconds) for r in risk_reports):
            return self._no_trade(instrument, now, "Risk report is stale.")
        if any(r.veto for r in risk_reports) or any(r.veto for r in reports):
            return Decision(instrument, now, "NO_TRADE", 1.0, "Risk veto overrides every directional signal.", tuple(r.agent_id for r in reports if r.veto), True)

        weights = defaultdict(float)
        supporters = defaultdict(list)
        for report in reports:
            if report.agent_id == "risk" or report.instrument != instrument:
                continue
            if not report.is_fresh(now, self.max_report_age_seconds) or report.signal not in ("LONG", "SHORT"):
                continue
            if report.confidence < self.min_confidence:
                continue
            weights[report.signal] += report.confidence
            supporters[report.signal].append(report.agent_id)
        if not weights:
            return self._no_trade(instrument, now, "No fresh directional reports met the confidence threshold.")
        action = max(weights, key=weights.get)
        other = "SHORT" if action == "LONG" else "LONG"
        if len(supporters[action]) < self.min_supporting_agents or weights[action] <= weights[other]:
            return self._no_trade(instrument, now, "Directional reports lack sufficient agreement.")
        total = weights[action] + weights[other]
        confidence = min(1.0, weights[action] / len(supporters[action]))
        return Decision(instrument, now, action, confidence, "Fresh reports agree and the risk gate passed.", tuple(supporters[action]), False)

    @staticmethod
    def _no_trade(instrument, now, rationale):
        return Decision(instrument, now, "NO_TRADE", 0.0, rationale)
