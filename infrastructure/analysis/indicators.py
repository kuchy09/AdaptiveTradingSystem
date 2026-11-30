"""Trailing indicators with explicit warm-up NaNs and no future inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from infrastructure.analysis.ohlc import prepare_ohlc


def add_indicators(
    candles: pd.DataFrame,
    ema_fast: int = 12,
    ema_slow: int = 26,
    rsi_period: int = 14,
    atr_period: int = 14,
    volatility_window: int = 20,
) -> pd.DataFrame:
    periods = (ema_fast, ema_slow, rsi_period, atr_period, volatility_window)
    if any(not isinstance(p, int) or p < 2 for p in periods):
        raise ValueError("Indicator periods must be integers >= 2.")
    if ema_fast >= ema_slow:
        raise ValueError("ema_fast must be smaller than ema_slow.")

    result = prepare_ohlc(candles)
    close = result.close
    result["ema_fast"] = close.ewm(span=ema_fast, adjust=False, min_periods=ema_fast).mean()
    result["ema_slow"] = close.ewm(span=ema_slow, adjust=False, min_periods=ema_slow).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50)
    result["rsi"] = rsi

    previous_close = close.shift(1)
    true_range = pd.concat(
        [(result.high - result.low), (result.high - previous_close).abs(),
         (result.low - previous_close).abs()], axis=1,
    ).max(axis=1)
    result["atr"] = true_range.rolling(atr_period, min_periods=atr_period).mean()
    result["realized_volatility"] = np.log(close).diff().rolling(
        volatility_window, min_periods=volatility_window,
    ).std(ddof=0)
    return result
