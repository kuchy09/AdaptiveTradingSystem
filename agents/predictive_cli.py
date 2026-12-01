"""CLI for evaluating a saved predictive model on the latest candle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.predictive import PredictiveAgent
from infrastructure.data.collector import DEFAULT_TIMEFRAMES
from infrastructure.data.storage import ParquetCandleStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit a predictive AgentReport from a saved XGBoost candidate.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframe", choices=DEFAULT_TIMEFRAMES, default="H1")
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--allow-candidate-research", action="store_true",
                        help="Emit research predictions from an unpromoted candidate; default is fail-closed FLAT")
    args = parser.parse_args()
    candles = ParquetCandleStore(args.data_dir).read(args.symbol, args.timeframe)
    if candles.empty:
        parser.error(f"No stored candles for {args.symbol} {args.timeframe} in {args.data_dir}")
    report = PredictiveAgent().predict_latest(
        candles, model_path=args.model, metadata_path=args.metadata,
        instrument=args.symbol, timeframe=args.timeframe,
        allow_candidate_research=args.allow_candidate_research,
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
