"""Adapter for a separately trained and registered prediction model."""

import json
from pathlib import Path

import numpy as np

from agents._base import make_report


class PredictiveAgent:
    agent_id = "predictive"

    def analyze_prediction(self, signal=None, confidence=0.0, instrument="XAUUSD", timeframe="H1", model_version=None, now=None):
        if signal not in ("LONG", "SHORT") or model_version is None:
            return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0, "No promoted predictive model supplied.", evidence=("model_unavailable",), timestamp=now)
        evidence = (f"model_version={model_version}",)
        return make_report(self.agent_id, instrument, timeframe, signal, confidence, f"Registered model proposed {signal}.", evidence=evidence, timestamp=now)

    def predict_latest(self, candles, *, model_path, metadata_path, instrument="XAUUSD", timeframe="H1",
                       allow_candidate_research=False, now=None):
        """Emit an AgentReport from a saved XGBoost candidate and matching metadata."""
        try:
            from xgboost import XGBClassifier
            from infrastructure.modeling.pipeline import apply_platt_scaler, make_supervised_frame

            model_path = Path(model_path)
            metadata_path = Path(metadata_path)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            registry_path = model_path.parent / "model_registry.json"
            registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"models": []}
            version = metadata.get("model_version", model_path.stem)
            registration = next((item for item in registry.get("models", []) if item.get("version") == version), None)
            promoted = registration is not None and registration.get("status") == "active"
            if not promoted and not allow_candidate_research:
                return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0,
                                   "Predictive model is not an approved active registry version.",
                                   evidence=(f"model_version={version}", "model_not_promoted"), timestamp=now)
            model = XGBClassifier()
            model.load_model(str(model_path))
            frame, _ = make_supervised_frame(candles, horizon=int(metadata["target"]["horizon_bars"]))
            selected = metadata["selected_features"]
            row = frame[selected].iloc[[-1]]
            if row.isna().any(axis=None) or not np.isfinite(row.to_numpy(dtype=float)).all():
                return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0,
                                   "Predictive features are not ready for the latest candle.",
                                   evidence=("prediction_unavailable=feature_warmup",), timestamp=now)
            raw_probability = float(model.predict_proba(row)[:, 1][0])
            probability = float(apply_platt_scaler([raw_probability], metadata["calibrator"])[0])
            threshold = float(metadata.get("threshold", 0.5))
            margin = float(metadata.get("directional_margin", 0.05))
            signal = "LONG" if probability >= threshold + margin else "SHORT" if probability <= threshold - margin else "FLAT"
            confidence = max(probability, 1 - probability) if signal != "FLAT" else 0.0
            horizon = int(metadata["target"]["horizon_bars"])
            return make_report(
                self.agent_id, instrument, timeframe, signal, confidence,
                f"Research model estimates {probability:.1%} probability of a higher close in {horizon} bars.",
                evidence=(f"model_version={version}", f"feature_definition={metadata['feature_definition_version']}",
                          f"target_horizon_bars={horizon}", f"probability_higher_close={probability:.6f}",
                          f"directional_threshold={threshold:.3f}", f"selected_features={','.join(selected)}"),
                invalidation=("new model/data version", "prediction horizon elapsed"),
                timestamp=now,
            )
        except Exception as exc:
            return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0,
                               "Predictive model or metadata is unavailable or invalid.",
                               evidence=(f"prediction_unavailable={type(exc).__name__}",), timestamp=now)
