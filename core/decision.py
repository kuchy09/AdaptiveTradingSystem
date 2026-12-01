"""Deterministic central decision policy with a mandatory matching risk gate."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime

from core.contracts import AgentReport, Decision, utc_now


DIRECTIONAL_AGENT_IDS = frozenset({
    "technical", "market_intelligence", "news_social", "predictive", "scalping", "strategy_selection",
})


class DecisionEngine:
    """Resolve fresh reports into LONG, SHORT, or explicit NO_TRADE.

    One report per known agent can vote in the selected instrument/timeframe
    group. Duplicate or conflicting context fails closed instead of amplifying
    an agent's vote. Explanations and language-model output are outside policy.
    """

    def __init__(
        self,
        min_confidence: float = 0.55,
        min_supporting_agents: int = 2,
        max_report_age_seconds: int = 600,
        min_vote_margin: float = 0.05,
    ):
        numeric_values = (min_confidence, min_vote_margin)
        if (any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numeric_values)
                or not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1
                or isinstance(min_supporting_agents, bool) or not isinstance(min_supporting_agents, int) or min_supporting_agents < 1
                or isinstance(max_report_age_seconds, bool) or not isinstance(max_report_age_seconds, int) or max_report_age_seconds < 1
                or not math.isfinite(min_vote_margin) or not 0 <= min_vote_margin < 1):
            raise ValueError("Invalid decision thresholds")
        self.min_confidence = min_confidence
        self.min_supporting_agents = min_supporting_agents
        self.max_report_age_seconds = max_report_age_seconds
        self.min_vote_margin = min_vote_margin

    def decide(
        self,
        reports: list[AgentReport],
        instrument: str,
        now: datetime | None = None,
        timeframe: str | None = None,
    ) -> Decision:
        if now is None:
            now = utc_now()
        elif not isinstance(now, datetime) or now.tzinfo is None:
            safe_instrument = instrument if isinstance(instrument, str) and instrument.strip() else "UNKNOWN"
            safe_timeframe = timeframe if isinstance(timeframe, str) and timeframe.strip() else None
            return self._no_trade(safe_instrument, "Invalid decision timestamp.", safe_timeframe)
        if not isinstance(instrument, str) or not instrument.strip():
            return self._no_trade("UNKNOWN", "Invalid decision instrument.", timeframe)
        if timeframe is not None and (not isinstance(timeframe, str) or not timeframe.strip()):
            return self._no_trade(instrument, "Invalid decision timeframe.")
        try:
            report_list = list(reports)
        except TypeError:
            return self._no_trade(instrument, "Agent report collection is invalid.", timeframe, now)
        if any(not isinstance(report, AgentReport) for report in report_list):
            return self._no_trade(instrument, "Malformed agent report supplied.", timeframe, now)

        instrument_reports = [report for report in report_list if report.instrument == instrument]
        all_risk_reports = [report for report in instrument_reports if report.agent_id == "risk"]
        if timeframe is None:
            if not all_risk_reports:
                return self._no_trade(instrument, "No matching risk report supplied for this instrument.", now=now)
            if len(all_risk_reports) != 1:
                return self._no_trade(instrument, "Expected exactly one risk report to establish the decision timeframe.", now=now)
            timeframe = all_risk_reports[0].timeframe
        risk_reports = [report for report in all_risk_reports if report.timeframe == timeframe]
        if not risk_reports:
            return self._no_trade(instrument, "No matching risk report supplied for this instrument and timeframe.", timeframe, now)
        if len(risk_reports) != 1:
            return self._no_trade(instrument, "Duplicate risk reports make the risk gate ambiguous.", timeframe, now)
        risk = risk_reports[0]
        if risk.signal != "FLAT":
            return self._no_trade(instrument, "Risk report must be non-directional.", timeframe, now)
        if not risk.is_fresh(now, self.max_report_age_seconds):
            return self._no_trade(instrument, "Risk report is stale or future-dated.", timeframe, now)
        if risk.veto:
            return Decision(
                instrument, now, "NO_TRADE", 1.0,
                "Risk veto overrides every directional signal.", ("risk",), True,
                timeframe=timeframe,
            )
        if risk.confidence < 0.5:
            return self._no_trade(instrument, "Risk report did not affirm a clear pass.", timeframe, now)

        context_reports = [report for report in instrument_reports if report.timeframe == timeframe]
        vetoed = [report.agent_id for report in context_reports if report.veto]
        if vetoed:
            return Decision(
                instrument, now, "NO_TRADE", 1.0,
                "An agent veto overrides every directional signal.", tuple(sorted(set(vetoed))), True,
                timeframe=timeframe,
            )

        directional = [
            report for report in context_reports
            if report.agent_id in DIRECTIONAL_AGENT_IDS
            and report.signal in {"LONG", "SHORT"}
        ]
        by_agent = defaultdict(list)
        for report in context_reports:
            if report.agent_id in DIRECTIONAL_AGENT_IDS:
                by_agent[report.agent_id].append(report)
        duplicates = sorted(agent_id for agent_id, items in by_agent.items() if len(items) > 1)
        if duplicates:
            return self._no_trade(
                instrument, "Duplicate reports cannot cast extra votes: " + ", ".join(duplicates),
                timeframe, now,
            )

        fresh = [
            report for report in directional
            if report.is_fresh(now, self.max_report_age_seconds)
            and report.confidence >= self.min_confidence
        ]
        if not fresh:
            return self._no_trade(instrument, "No fresh directional reports met the confidence threshold.", timeframe, now)

        weights = defaultdict(float)
        supporters = defaultdict(list)
        for report in fresh:
            weights[report.signal] += report.confidence
            supporters[report.signal].append(report.agent_id)
        long_weight, short_weight = weights["LONG"], weights["SHORT"]
        total_weight = long_weight + short_weight
        if total_weight <= 0:
            return self._no_trade(instrument, "No directional support was available.", timeframe, now)
        action = "LONG" if long_weight > short_weight else "SHORT" if short_weight > long_weight else None
        if action is None:
            return self._no_trade(instrument, "Directional reports are tied.", timeframe, now)
        opposing = "SHORT" if action == "LONG" else "LONG"
        margin = abs(long_weight - short_weight) / total_weight
        if len(supporters[action]) < self.min_supporting_agents or margin < self.min_vote_margin:
            return self._no_trade(
                instrument,
                f"Insufficient distinct-agent support or vote margin ({action}={len(supporters[action])}, margin={margin:.3f}).",
                timeframe, now,
            )
        average_support = weights[action] / len(supporters[action])
        winning_share = weights[action] / total_weight
        confidence = min(1.0, average_support * (0.5 + 0.5 * winning_share))
        if confidence < self.min_confidence:
            return self._no_trade(
                instrument, f"Consensus confidence {confidence:.3f} is below threshold {self.min_confidence:.3f}.",
                timeframe, now,
            )
        rationale = (
            f"Risk gate passed; {action} has {len(supporters[action])} distinct fresh supporters "
            f"and vote margin {margin:.3f} (LONG weight {long_weight:.3f}, "
            f"SHORT weight {short_weight:.3f}; {opposing} opposed)."
        )
        return Decision(
            instrument, now, action, confidence, rationale,
            tuple(sorted(supporters[action])), False, timeframe=timeframe,
        )

    @staticmethod
    def _no_trade(instrument, rationale, timeframe=None, now=None):
        return Decision(instrument, now or utc_now(), "NO_TRADE", 0.0, rationale, timeframe=timeframe)
