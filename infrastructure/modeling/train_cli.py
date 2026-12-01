"""CLI for reproducible walk-forward predictive model research."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infrastructure.data.collector import DEFAULT_TIMEFRAMES
from infrastructure.data.storage import ParquetCandleStore
from infrastructure.modeling.evaluation import OptionalModelDependencyError
from infrastructure.modeling.pipeline import run_predictive_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate optional predictive models on stored candles.")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframes", nargs="+", choices=DEFAULT_TIMEFRAMES, default=["H1"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/phase6"))
    parser.add_argument("--horizon", type=int, default=3, help="Future candle bars used for the direction target")
    parser.add_argument("--feature-count", type=int, default=8)
    args = parser.parse_args()
    if args.horizon < 1 or args.feature_count < 1:
        parser.error("--horizon and --feature-count must be positive")

    store = ParquetCandleStore(args.data_dir)
    reports = {}
    for timeframe in args.timeframes:
        candles = store.read(args.symbol, timeframe)
        if candles.empty:
            parser.error(f"No stored candles for {args.symbol} {timeframe} in {args.data_dir}")
        try:
            reports[timeframe] = run_predictive_experiment(
                candles, symbol=args.symbol, timeframe=timeframe,
                output_dir=args.output_dir, horizon=args.horizon, feature_count=args.feature_count,
            )
        except OptionalModelDependencyError as exc:
            parser.error(str(exc))
    summary = {
        timeframe: {
            "report_path": report["report_path"],
            "xgboost_version": report["xgboost_candidate"]["version"],
            "hmm_version": report["hmm_candidate"]["version"],
            "out_of_sample_metrics": report["walk_forward"]["out_of_sample_metrics"],
            "prevalence_baseline_metrics": report["walk_forward"]["prevalence_baseline_metrics"],
            "promotion_eligible": report["walk_forward"]["passed"],
        }
        for timeframe, report in reports.items()
    }
    print(json.dumps({"schema_version": 1, "experiments": summary}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
