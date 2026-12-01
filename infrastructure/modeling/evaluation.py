"""Time-ordered evaluation helpers and optional model trainers."""

from __future__ import annotations

import numpy as np
import pandas as pd


class OptionalModelDependencyError(RuntimeError):
    pass


def walk_forward_splits(
    n_samples: int, min_train_size: int, test_size: int,
    step_size: int | None = None, purge: int = 0,
):
    """Return expanding-window splits, purging outcomes that overlap the test."""
    step = test_size if step_size is None else step_size
    if n_samples < 1 or min_train_size < 2 or test_size < 1 or step < 1 or purge < 0:
        raise ValueError("Invalid walk-forward split sizes")
    splits = []
    test_start = min_train_size
    while test_start + test_size <= n_samples:
        test_end = test_start + test_size
        train_end = test_start - purge
        if train_end < 2:
            raise ValueError("purge leaves fewer than two training rows")
        splits.append((slice(0, train_end), slice(test_start, test_end)))
        test_start += step
    return splits


def future_direction_labels(close: pd.Series, horizon: int = 1) -> pd.Series:
    """Binary future direction target; trailing rows without outcomes are NaN."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    future = close.shift(-horizon)
    labels = pd.Series(np.nan, index=close.index, dtype="float64")
    valid = future.notna() & close.notna() & np.isfinite(close) & np.isfinite(future)
    labels.loc[valid & (future > close)] = 1.0
    labels.loc[valid & (future < close)] = 0.0
    return labels


def select_features_training_only(features: pd.DataFrame, labels: pd.Series, k: int) -> list[str]:
    """Rank numeric features by absolute training-fold correlation with labels."""
    if k < 1 or not features.index.equals(labels.index):
        raise ValueError("k must be positive and feature/label indices must match")
    valid = labels.notna() & features.notna().all(axis=1)
    x = features.loc[valid].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(labels.loc[valid], errors="coerce")
    if len(x) < 3 or y.nunique() < 2:
        raise ValueError("Feature selection needs at least 3 rows and 2 label classes")
    scores = x.corrwith(y).abs().replace([np.inf, -np.inf], np.nan).dropna()
    if scores.empty:
        raise ValueError("No numeric features have a usable training correlation")
    return scores.sort_values(ascending=False, kind="stable").head(k).index.tolist()


def train_xgboost(features: pd.DataFrame, labels: pd.Series, params: dict | None = None):
    try:
        from xgboost import XGBClassifier
    except (ImportError, OSError) as exc:
        raise OptionalModelDependencyError("Install a compatible xgboost build before training.") from exc
    valid = labels.notna() & features.notna().all(axis=1)
    if valid.sum() < 10:
        raise ValueError("At least 10 complete labelled rows are required")
    model_params = {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.04,
                    "subsample": 0.8, "colsample_bytree": 0.8,
                    "eval_metric": "logloss", "random_state": 17}
    model_params.update(params or {})
    model = XGBClassifier(**model_params)
    model.fit(features.loc[valid], labels.loc[valid].astype(int))
    return model


def train_hmm(observations: np.ndarray, n_states: int = 3):
    try:
        from hmmlearn.hmm import GaussianHMM
    except (ImportError, OSError) as exc:
        raise OptionalModelDependencyError("Install a compatible hmmlearn build before training.") from exc
    values = np.asarray(observations, dtype=float)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or len(values) < max(30, n_states * 10) or not np.isfinite(values).all():
        raise ValueError("HMM observations must be a finite 2D array with sufficient rows")
    model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=200, random_state=17)
    model.fit(values)
    return model
