"""Reproducible, leakage-aware XGBoost and HMM research pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from infrastructure.analysis.indicators import add_indicators
from infrastructure.modeling.evaluation import (
    OptionalModelDependencyError,
    future_direction_labels,
    select_features_training_only,
    train_hmm,
    train_xgboost,
    walk_forward_splits,
)
from infrastructure.modeling.registry import ModelRegistry


FEATURE_VERSION = "predictive-features-v1"
TARGET_HORIZON = 3
FEATURE_COLUMNS = (
    "return_1", "return_3", "return_6", "return_volatility_10",
    "ema_spread_atr", "rsi_scaled", "atr_fraction", "realized_volatility",
    "candle_body_fraction", "candle_range_atr", "volume_change",
)


def make_supervised_frame(candles: pd.DataFrame, horizon: int = TARGET_HORIZON):
    """Build trailing-only features and a future-direction label in candle order."""
    frame = add_indicators(candles)
    close = frame.close.astype(float)
    log_return = np.log(close).diff()
    frame["return_1"] = log_return
    frame["return_3"] = np.log(close / close.shift(3))
    frame["return_6"] = np.log(close / close.shift(6))
    frame["return_volatility_10"] = log_return.rolling(10, min_periods=10).std(ddof=0)
    frame["ema_spread_atr"] = (frame.ema_fast - frame.ema_slow) / frame.atr.replace(0, np.nan)
    frame["rsi_scaled"] = frame.rsi / 100.0
    frame["atr_fraction"] = frame.atr / close
    frame["candle_body_fraction"] = (frame.close - frame.open) / close
    frame["candle_range_atr"] = (frame.high - frame.low) / frame.atr.replace(0, np.nan)
    frame["volume_change"] = np.log1p(frame.tick_volume.clip(lower=0)).diff()
    frame["target"] = future_direction_labels(close, horizon=horizon)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame, list(FEATURE_COLUMNS)


def _logit(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt_scaler(probabilities, labels, iterations: int = 100):
    """Fit a two-parameter logistic calibrator on a later training-only slice."""
    x = np.column_stack([np.ones(len(probabilities)), _logit(probabilities)])
    y = np.asarray(labels, dtype=float)
    if len(y) < 10 or np.unique(y).size != 2:
        raise ValueError("Calibration needs at least 10 rows and both label classes")
    beta = np.array([0.0, 1.0])
    for _ in range(iterations):
        z = np.clip(x @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        gradient = x.T @ (p - y) + 1e-4 * beta
        weights = np.maximum(p * (1 - p), 1e-8)
        hessian = (x.T * weights) @ x + np.eye(2) * 1e-4
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return beta.tolist()


def apply_platt_scaler(probabilities, parameters):
    intercept, slope = parameters
    z = np.clip(intercept + slope * _logit(probabilities), -30, 30)
    return 1 / (1 + np.exp(-z))


def classification_metrics(labels, probabilities):
    y = np.asarray(labels, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    predicted = p >= 0.5
    recalls = [float(np.mean(predicted[y == klass] == bool(klass)))
               for klass in (0, 1) if np.any(y == klass)]
    return {
        "rows": int(len(y)),
        "positive_rate": float(np.mean(y)),
        "accuracy": float(np.mean(predicted == y)),
        "balanced_accuracy": float(np.mean(recalls)) if len(recalls) == 2 else None,
        "brier_score": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def _fit_fold(features, labels, train_positions, test_positions, feature_count, seed):
    y_train = labels.iloc[train_positions]
    x_train = features.iloc[train_positions]
    # The final fifth of each training fold is reserved for probability calibration.
    calibration_start = int(len(train_positions) * 0.8)
    calibration_positions = train_positions[calibration_start:]
    base_positions = train_positions[:calibration_start]
    y_base = labels.iloc[base_positions]
    if len(base_positions) < 50 or y_base.nunique() != 2:
        raise ValueError("Training fold is too small or contains only one class")
    selected = select_features_training_only(features.iloc[base_positions], labels.iloc[base_positions], feature_count)
    model = train_xgboost(
        features.iloc[base_positions][selected], labels.iloc[base_positions],
        {"n_estimators": 160, "max_depth": 3, "learning_rate": 0.04,
         "subsample": 0.8, "colsample_bytree": 0.8, "eval_metric": "logloss",
         "random_state": seed, "n_jobs": 1, "tree_method": "hist"},
    )
    raw_calibration = model.predict_proba(features.iloc[calibration_positions][selected])[:, 1]
    calibration_labels = labels.iloc[calibration_positions]
    calibrator = fit_platt_scaler(raw_calibration, calibration_labels)
    raw_test = model.predict_proba(features.iloc[test_positions][selected])[:, 1]
    calibrated = apply_platt_scaler(raw_test, calibrator)
    baseline = np.full(len(test_positions), float(y_base.mean()))
    return selected, calibrated, baseline, model, calibrator, base_positions


def _dataset_fingerprint(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S.%f%z", lineterminator="\n").encode()
    return hashlib.sha256(payload).hexdigest()


def run_predictive_experiment(
    candles: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    output_dir: str | Path,
    min_train_fraction: float = 0.55,
    test_fraction: float = 0.15,
    feature_count: int = 8,
    horizon: int = TARGET_HORIZON,
    acceptance: dict | None = None,
):
    """Run purged expanding-window XGBoost validation and fit final XGBoost/HMM candidates."""
    output_dir = Path(output_dir)
    frame, feature_columns = make_supervised_frame(candles, horizon=horizon)
    valid = frame[list(feature_columns)].notna().all(axis=1) & frame.target.notna()
    data = frame.loc[valid].reset_index(drop=True)
    if len(data) < 300:
        raise ValueError(f"Need at least 300 complete labelled rows; found {len(data)}")
    features = data[list(feature_columns)].astype(float)
    labels = data.target.astype(int)
    test_size = max(50, int(len(data) * test_fraction))
    min_train = max(200, int(len(data) * min_train_fraction))
    if min_train + test_size > len(data):
        min_train = max(150, len(data) - test_size)
    splits = walk_forward_splits(len(data), min_train, test_size, purge=horizon)
    if len(splits) < 2:
        raise ValueError("Need at least two out-of-sample folds; reduce test_fraction or collect more candles")

    predictions, baselines, actuals, fold_reports, selected_per_fold = [], [], [], [], []
    for fold_no, (train_slice, test_slice) in enumerate(splits, start=1):
        train_positions = np.arange(train_slice.start, train_slice.stop)
        test_positions = np.arange(test_slice.start, test_slice.stop)
        selected, calibrated, baseline, _model, _calibrator, _base = _fit_fold(
            features, labels, train_positions, test_positions, feature_count, 17 + fold_no,
        )
        y_test = labels.iloc[test_positions].to_numpy()
        predictions.extend(calibrated.tolist())
        baselines.extend(baseline.tolist())
        actuals.extend(y_test.tolist())
        selected_per_fold.append(selected)
        fold_reports.append({
            "fold": fold_no,
            "train_start": data.time.iloc[train_slice.start].isoformat(),
            "train_end": data.time.iloc[train_slice.stop - 1].isoformat(),
            "test_start": data.time.iloc[test_slice.start].isoformat(),
            "test_end": data.time.iloc[test_slice.stop - 1].isoformat(),
            "purged_rows": horizon,
            "selected_features": selected,
            "metrics": classification_metrics(y_test, calibrated),
            "prevalence_baseline_metrics": classification_metrics(y_test, baseline),
        })
    y_oos = np.asarray(actuals, dtype=int)
    p_oos = np.asarray(predictions, dtype=float)
    p_baseline = np.asarray(baselines, dtype=float)
    model_metrics = classification_metrics(y_oos, p_oos)
    baseline_metrics = classification_metrics(y_oos, p_baseline)
    criteria = {"min_oos_rows": 250, "minimum_balanced_accuracy": 0.5,
                "must_beat_prevalence_baseline_brier": True}
    criteria.update(acceptance or {})
    validation_passed = (
        model_metrics["rows"] >= criteria["min_oos_rows"]
        and model_metrics["balanced_accuracy"] is not None
        and model_metrics["balanced_accuracy"] >= criteria["minimum_balanced_accuracy"]
        and (not criteria["must_beat_prevalence_baseline_brier"]
             or model_metrics["brier_score"] < baseline_metrics["brier_score"])
    )

    # Final deployable research candidate: select/train on the earlier 80%, calibrate on the last 20%.
    positions = np.arange(len(data))
    calibration_start = int(len(positions) * 0.8)
    base_positions, calibration_positions = positions[:calibration_start], positions[calibration_start:]
    final_features = select_features_training_only(features.iloc[base_positions], labels.iloc[base_positions], feature_count)
    final_model = train_xgboost(
        features.iloc[base_positions][final_features], labels.iloc[base_positions],
        {"n_estimators": 160, "max_depth": 3, "learning_rate": 0.04,
         "subsample": 0.8, "colsample_bytree": 0.8, "eval_metric": "logloss",
         "random_state": 17, "n_jobs": 1, "tree_method": "hist"},
    )
    final_calibrator = fit_platt_scaler(
        final_model.predict_proba(features.iloc[calibration_positions][final_features])[:, 1],
        labels.iloc[calibration_positions],
    )

    fingerprint = _dataset_fingerprint(candles)
    version_base = f"{symbol.lower()}_{timeframe.lower()}_{fingerprint[:10]}"
    output_dir.mkdir(parents=True, exist_ok=True)
    xgb_artifact = output_dir / f"{version_base}_xgb.json"
    final_model.save_model(str(xgb_artifact))
    metadata = {
        "schema_version": 1, "feature_definition_version": FEATURE_VERSION,
        "target": {"name": f"future_close_direction_{horizon}_bars", "horizon_bars": horizon,
                   "positive_class": "higher close"}, "calibrator": final_calibrator,
        "selected_features": final_features, "threshold": 0.5,
        "directional_margin": 0.05, "model_version": f"{version_base}_xgb",
        "training_rows": int(len(base_positions)), "calibration_rows": int(len(calibration_positions)),
    }
    xgb_metadata = output_dir / f"{version_base}_xgb.json.metadata.json"
    xgb_metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Fit an unsupervised Gaussian HMM on training-only return/volatility observations.
    hmm_columns = ["return_1", "return_volatility_10", "atr_fraction"]
    hmm_values = features[hmm_columns].to_numpy(dtype=float)
    hmm_train = hmm_values[base_positions]
    hmm_mean, hmm_std = hmm_train.mean(axis=0), hmm_train.std(axis=0)
    hmm_std = np.where(hmm_std < 1e-12, 1.0, hmm_std)
    hmm_scaled = (hmm_train - hmm_mean) / hmm_std
    hmm_model = train_hmm(hmm_scaled, n_states=3)
    hmm_artifact = output_dir / f"{version_base}_hmm.joblib"
    try:
        import joblib
    except (ImportError, OSError) as exc:
        raise OptionalModelDependencyError("Install joblib (provided by scikit-learn) to persist the HMM.") from exc
    joblib.dump({"model": hmm_model, "mean": hmm_mean, "scale": hmm_std,
                 "features": hmm_columns, "feature_definition_version": FEATURE_VERSION}, hmm_artifact)
    hmm_log_likelihood = float(hmm_model.score((hmm_values[calibration_positions] - hmm_mean) / hmm_std))

    registry = ModelRegistry(output_dir / "model_registry.json")
    training_start = data.time.iloc[base_positions[0]].isoformat()
    training_end = data.time.iloc[base_positions[-1]].isoformat()
    validation_metadata = {
        "out_of_sample": model_metrics,
        "prevalence_baseline": baseline_metrics,
        "acceptance_criteria": criteria,
        "criteria_passed": bool(validation_passed),
        "folds": fold_reports,
        "feature_selection_per_fold": selected_per_fold,
        "probability_calibration": "Platt scaling fitted on the trailing 20% of each training fold",
        "target_horizon_bars": horizon,
        "purge_bars": horizon,
    }
    xgb_record = registry.register_candidate(
        version=f"{version_base}_xgb", model_type="xgboost_binary_direction",
        dataset_fingerprint=fingerprint, features=final_features,
        training_period=(training_start, training_end), validation_metrics=validation_metadata,
        validation_passed=bool(validation_passed), artifact_path=str(xgb_artifact),
        training_metadata={"feature_definition_version": FEATURE_VERSION, "target_horizon_bars": horizon,
                          "calibration_rows": len(calibration_positions), "random_state": 17},
    )
    hmm_record = registry.register_candidate(
        version=f"{version_base}_hmm", model_type="gaussian_hmm_regime",
        dataset_fingerprint=fingerprint, features=hmm_columns,
        training_period=(training_start, training_end),
        validation_metrics={"calibration_sequence_log_likelihood": hmm_log_likelihood,
                            "interpretation": "unsupervised regime model; predictive promotion gate not satisfied"},
        validation_passed=False, artifact_path=str(hmm_artifact),
        training_metadata={"feature_definition_version": FEATURE_VERSION, "n_states": 3,
                          "scaling_mean": hmm_mean.tolist(), "scaling_std": hmm_std.tolist()},
    )
    report = {
        "schema_version": 1, "symbol": symbol, "timeframe": timeframe,
        "dataset_fingerprint": fingerprint, "input_candles": int(len(candles)),
        "complete_labelled_rows": int(len(data)), "first_candle_utc": candles.time.iloc[0].isoformat(),
        "last_candle_utc": candles.time.iloc[-1].isoformat(),
        "feature_definition_version": FEATURE_VERSION, "feature_columns": feature_columns,
        "target": {"name": f"future_close_direction_{horizon}_bars", "positive_class": "higher close",
                   "tail_unlabelled_rows": horizon},
        "walk_forward": {"folds": fold_reports, "out_of_sample_metrics": model_metrics,
                         "prevalence_baseline_metrics": baseline_metrics,
                         "acceptance_criteria": criteria, "passed": bool(validation_passed)},
        "xgboost_candidate": xgb_record,
        "hmm_candidate": hmm_record,
        "caveat": "Historical walk-forward results are research evidence, not proof of future predictive performance or profitability. No model is automatically promoted.",
    }
    report_path = output_dir / f"{version_base}_report.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return report
