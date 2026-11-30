"""Adapter for a separately trained and registered prediction model."""

from agents._base import make_report


class PredictiveAgent:
    agent_id = "predictive"

    def analyze_prediction(self, signal=None, confidence=0.0, instrument="XAUUSD", timeframe="H1", model_version=None):
        if signal not in ("LONG", "SHORT") or model_version is None:
            return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0, "No promoted predictive model supplied.", evidence=("model_unavailable",))
        evidence = (f"model_version={model_version}",)
        return make_report(self.agent_id, instrument, timeframe, signal, confidence, f"Registered model proposed {signal}.", evidence=evidence)
