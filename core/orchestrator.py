"""Decision pipeline: deterministic policy first, optional Qwen explanation second."""

from __future__ import annotations

from core.decision import DecisionEngine
from core.contracts import AgentReport


class DecisionOrchestrator:
    def __init__(self, decision_engine: DecisionEngine | None = None, explainer=None):
        self.decision_engine = decision_engine or DecisionEngine()
        self.explainer = explainer

    def evaluate(self, reports, instrument: str, now=None, timeframe: str | None = None) -> dict:
        try:
            report_list = list(reports)
        except TypeError:
            report_list = None
        decision = self.decision_engine.decide(
            report_list, instrument, now=now, timeframe=timeframe,
        )
        explanation = None
        explanation_error = None
        if self.explainer is not None:
            try:
                safe_reports = [
                    report.to_dict() for report in (report_list or [])
                    if isinstance(report, AgentReport)
                    and report.instrument == instrument
                    and (timeframe is None or report.timeframe == timeframe)
                ]
                explanation = self.explainer.explain(
                    decision.to_dict(), safe_reports,
                )
            except Exception as exc:
                # The language model is explanatory only; failure cannot alter policy output.
                explanation_error = type(exc).__name__
        return {"decision": decision, "explanation": explanation, "explanation_error": explanation_error}
