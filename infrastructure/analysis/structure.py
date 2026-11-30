"""Swing structure confirmed only after the required right-hand bars close."""

from __future__ import annotations

import pandas as pd

from infrastructure.analysis.ohlc import prepare_ohlc


SWING_COLUMNS = ["confirmed_at", "pivot_at", "kind", "price"]


def confirmed_swings(candles: pd.DataFrame, left: int = 3, right: int = 3) -> pd.DataFrame:
    if left < 1 or right < 1:
        raise ValueError("left and right must be positive integers.")
    frame = prepare_ohlc(candles)
    rows = []
    for confirmed_idx in range(left + right, len(frame)):
        pivot_idx = confirmed_idx - right
        window = frame.iloc[pivot_idx - left:pivot_idx + right + 1]
        high = frame.high.iloc[pivot_idx]
        low = frame.low.iloc[pivot_idx]
        if high == window.high.max() and (window.high == high).sum() == 1:
            rows.append({"confirmed_at": frame.time.iloc[confirmed_idx], "pivot_at": frame.time.iloc[pivot_idx], "kind": "HIGH", "price": float(high)})
        if low == window.low.min() and (window.low == low).sum() == 1:
            rows.append({"confirmed_at": frame.time.iloc[confirmed_idx], "pivot_at": frame.time.iloc[pivot_idx], "kind": "LOW", "price": float(low)})
    return pd.DataFrame(rows, columns=SWING_COLUMNS)


def latest_levels(swings: pd.DataFrame, as_of=None) -> dict:
    if not set(SWING_COLUMNS).issubset(swings.columns):
        raise ValueError(f"swings must contain {SWING_COLUMNS}")
    frame = swings.copy()
    if as_of is not None:
        as_of = pd.to_datetime(as_of, utc=True)
        frame = frame[pd.to_datetime(frame.confirmed_at, utc=True) <= as_of]
    highs = frame[frame.kind == "HIGH"]
    lows = frame[frame.kind == "LOW"]
    return {
        "resistance": float(highs.iloc[-1].price) if not highs.empty else None,
        "support": float(lows.iloc[-1].price) if not lows.empty else None,
    }
