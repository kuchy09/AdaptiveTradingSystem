"""Deterministic trailing trend and volatility regime labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from infrastructure.analysis.indicators import add_indicators


def classify_regime(
    candles: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    atr_period: int = 14,
    volatility_window: int = 30,
    trend_threshold: float = 0.8,
    volatility_transition_multiple: float = 1.5,
    realized_volatility_window: int = 20,
) -> pd.DataFrame:
    if not np.isfinite(trend_threshold) or trend_threshold <= 0 or not np.isfinite(volatility_transition_multiple) or volatility_transition_multiple <= 1:
        raise ValueError("Regime thresholds must be finite and positive; transition multiple must exceed 1.")
    if not isinstance(volatility_window, int) or volatility_window < 3:
        raise ValueError("volatility_window must be an integer >= 3")
    if not isinstance(realized_volatility_window, int) or realized_volatility_window < 2:
        raise ValueError("realized_volatility_window must be an integer >= 2")
    frame = add_indicators(
        candles, ema_fast=fast_period, ema_slow=slow_period,
        atr_period=atr_period, volatility_window=realized_volatility_window,
    )
    frame["trend_strength"] = (frame.ema_fast - frame.ema_slow) / frame.atr.replace(0, np.nan)
    frame["atr_fraction"] = frame.atr / frame.close
    prior_median_vol = frame.atr_fraction.rolling(volatility_window, min_periods=volatility_window).median().shift(1)
    frame["volatility_transition"] = frame.atr_fraction > (prior_median_vol * volatility_transition_multiple)
    low_band = frame.atr_fraction.rolling(volatility_window, min_periods=volatility_window).quantile(0.2)
    high_band = frame.atr_fraction.rolling(volatility_window, min_periods=volatility_window).quantile(0.8)
    frame["volatility_regime"] = np.select(
        [frame.atr_fraction < low_band, frame.atr_fraction > high_band],
        ["LOW", "HIGH"], default="NORMAL",
    )
    volatility_ready = frame.atr_fraction.notna() & low_band.notna() & high_band.notna()
    frame.loc[~volatility_ready, "volatility_regime"] = "UNKNOWN"
    frame["regime"] = "RANGE"
    valid = frame.trend_strength.notna() & frame.atr_fraction.notna()
    frame.loc[~valid, "regime"] = "UNKNOWN"
    frame.loc[valid & (frame.trend_strength >= trend_threshold), "regime"] = "TREND_UP"
    frame.loc[valid & (frame.trend_strength <= -trend_threshold), "regime"] = "TREND_DOWN"
    transition = valid & frame.volatility_transition.fillna(False)
    frame.loc[transition, "regime"] = "TRANSITION"
    return frame
