"""Common input checks for market analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("OHLC input must be a non-empty DataFrame.")
    required = {"time", "open", "high", "low", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing OHLC columns: {sorted(missing)}")
    result = frame.copy()
    result["time"] = pd.to_datetime(result["time"], utc=True, errors="coerce")
    if result.time.isna().any() or result.time.duplicated().any():
        raise ValueError("Timestamps must be valid and unique.")
    for column in ("open", "high", "low", "close"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    prices = result[["open", "high", "low", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("OHLC prices must be finite and positive.")
    invalid = ((result.high < result.low) | (result.high < result.open)
               | (result.high < result.close) | (result.low > result.open)
               | (result.low > result.close))
    if invalid.any():
        raise ValueError("Candle data failed OHLC validation.")
    return result.sort_values("time", kind="stable").reset_index(drop=True)
