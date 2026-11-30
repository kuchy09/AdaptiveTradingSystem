"""Decision pipeline: deterministic policy first, optional Qwen explanation second."""

from __future__ import annotations

from core.decision import DecisionEngine


class DecisionOrchestrator:
    def __init__(self, decision_engine: DecisionEngine | None = None, explainer=None):
        self.decision_engine = decision_engine or DecisionEngine()
        self.explainer = explainer

    def evaluate(self, reports, instrument: str, now=None) -> dict:
        decision = self.decision_engine.decide(reports, instrument, now=now)
        explanation = None
        explanation_error = None
        if self.explainer is not None:
            try:
                explanation = self.explainer.explain(
                    decision.to_dict(), [report.to_dict() for report in reports],
                )
            except Exception as exc:
                # The language model is explanatory only; failure cannot alter policy output.
                explanation_error = type(exc).__name__
        return {"decision": decision, "explanation": explanation, "explanation_error": explanation_error}
