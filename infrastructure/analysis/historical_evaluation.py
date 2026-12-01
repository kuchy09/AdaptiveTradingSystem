"""Reproducible historical evaluation of deterministic market intelligence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from infrastructure.analysis.ohlc import prepare_ohlc
from infrastructure.analysis.regime import classify_regime
from infrastructure.analysis.structure import confirmed_swings, latest_levels
from infrastructure.data.collector import DEFAULT_TIMEFRAMES
from infrastructure.data.storage import ParquetCandleStore

INTERVAL_MINUTES = {"M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}
CAUSAL_COLUMNS = (
    "ema_fast", "ema_slow", "rsi", "atr", "realized_volatility",
    "trend_strength", "atr_fraction", "volatility_transition",
    "volatility_regime", "regime",
)


def _same_prefix(full: pd.DataFrame, prefix: pd.DataFrame, rows: int) -> bool:
    for column in CAUSAL_COLUMNS:
        left = full[column].iloc[:rows].reset_index(drop=True)
        right = prefix[column].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(left.dtype):
            if not np.allclose(left.to_numpy(dtype=float), right.to_numpy(dtype=float), equal_nan=True):
                return False
        elif not left.equals(right):
            return False
    return True


def evaluate_market_intelligence(candles: pd.DataFrame, instrument: str, timeframe: str) -> dict:
    """Summarize historical features and verify appended future rows do not rewrite a prefix."""
    if timeframe not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    data = prepare_ohlc(candles)
    features = classify_regime(data)
    swings = confirmed_swings(data)
    row_count = len(data)
    split = max(1, row_count // 2)
    prefix = classify_regime(data.iloc[:split].copy())
    feature_prefix_stable = _same_prefix(features, prefix, split)
    cutoff = data.time.iloc[split - 1]
    confirmed_full_prefix = swings[pd.to_datetime(swings.confirmed_at, utc=True) <= cutoff].reset_index(drop=True)
    swings_prefix = confirmed_swings(data.iloc[:split].copy()).reset_index(drop=True)
    swings_prefix_stable = confirmed_full_prefix.equals(swings_prefix)

    indicators = ("ema_fast", "ema_slow", "rsi", "atr", "realized_volatility", "trend_strength", "atr_fraction")
    warmup_missing = {name: int(features[name].isna().sum()) for name in indicators}
    first_defined = {}
    for name in indicators:
        defined = features.loc[features[name].notna(), "time"]
        first_defined[name] = defined.iloc[0].isoformat() if not defined.empty else None

    regimes = features.regime.value_counts().sort_index().to_dict()
    vol_regimes = features.volatility_regime.value_counts().sort_index().to_dict()
    time_delta = data.time.diff().dropna()
    unexpected_interval_gaps = int((time_delta > pd.Timedelta(minutes=INTERVAL_MINUTES[timeframe])).sum())
    latest = features.iloc[-1]
    levels = latest_levels(swings, as_of=latest.time)

    return {
        "schema_version": 1,
        "feature_definition_version": "market-intel-v1",
        "parameters": {
            "ema_fast": 12, "ema_slow": 26, "rsi_period": 14, "atr_period": 14,
            "realized_volatility_window": 20, "regime_volatility_window": 30,
            "trend_strength_threshold": 0.8, "volatility_transition_multiple": 1.5,
            "swing_left_bars": 3, "swing_right_bars": 3,
        },
        "instrument": instrument,
        "timeframe": timeframe,
        "data_validation": {
            "candle_count": row_count,
            "timestamps_utc_sorted_unique": bool(data.time.is_monotonic_increasing and not data.time.duplicated().any()),
            "ohlc_validation_passed": True,
            "first_candle_utc": data.time.iloc[0].isoformat(),
            "last_candle_utc": data.time.iloc[-1].isoformat(),
            "gaps_over_nominal_interval": unexpected_interval_gaps,
        },
        "feature_warmup": {
            "missing_observations": warmup_missing,
            "first_defined_utc": first_defined,
            "volatility_regime_unknown_count": int((features.volatility_regime == "UNKNOWN").sum()),
        },
        "regime_distribution": {str(key): int(value) for key, value in regimes.items()},
        "volatility_distribution": {str(key): int(value) for key, value in vol_regimes.items()},
        "volatility_transition_count": int(features.volatility_transition.sum()),
        "confirmed_swings": {
            "total": int(len(swings)),
            "highs": int((swings.kind == "HIGH").sum()),
            "lows": int((swings.kind == "LOW").sum()),
            "latest_support": levels["support"],
            "latest_resistance": levels["resistance"],
        },
        "no_lookahead_prefix_check": {
            "prefix_rows_checked": split,
            "trailing_features_and_regimes_stable": feature_prefix_stable,
            "confirmed_swings_stable": swings_prefix_stable,
            "passed": feature_prefix_stable and swings_prefix_stable,
        },
        "interpretation": "Descriptive indicator/regime coverage and causality check only; this report does not measure predictive accuracy or profitability.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deterministic market intelligence on stored candles.")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframes", nargs="+", choices=DEFAULT_TIMEFRAMES, default=list(DEFAULT_TIMEFRAMES))
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--output", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args()
    store = ParquetCandleStore(args.data_dir)
    report = {
        "schema_version": 1,
        "reports": {
            timeframe: evaluate_market_intelligence(store.read(args.symbol, timeframe), args.symbol, timeframe)
            for timeframe in args.timeframes
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
