"""Validation helpers for normalized MT5 candle frames."""

from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = (
    "time", "open", "high", "low", "close",
    "tick_volume", "spread", "real_volume",
)
PRICE_COLUMNS = ("open", "high", "low", "close")


def validate_candles(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted, UTC-normalized copy or raise ``ValueError``."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Candles must be a pandas DataFrame.")
    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing candle columns: {sorted(missing)}")
    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    result["time"] = pd.to_datetime(result["time"], utc=True, errors="coerce")
    if result["time"].isna().any():
        raise ValueError("Candle timestamps must be valid.")
    for col in (*PRICE_COLUMNS, "tick_volume", "spread", "real_volume"):
        result[col] = pd.to_numeric(result[col], errors="coerce")
    if result[list(PRICE_COLUMNS)].isna().any().any():
        raise ValueError("Candle prices must be numeric and present.")
    if (result[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("Candle prices must be positive.")
    if result[["tick_volume", "spread", "real_volume"]].isna().any().any():
        raise ValueError("Candle volume and spread values must be numeric and present.")
    invalid = (
        (result.high < result.low) | (result.high < result.open)
        | (result.high < result.close) | (result.low > result.open)
        | (result.low > result.close)
    )
    if invalid.any():
        raise ValueError("Candle data failed OHLC validation.")
    if result["time"].duplicated().any():
        raise ValueError("Input contains duplicate candle timestamps.")
    return result.sort_values("time", kind="stable").reset_index(drop=True)
