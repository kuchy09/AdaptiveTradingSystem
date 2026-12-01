"""CLI for running MarketIntelligenceAgent on stored candles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.market import MarketIntelligenceAgent
from infrastructure.data.collector import DEFAULT_TIMEFRAMES
from infrastructure.data.storage import ParquetCandleStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic market intelligence on stored candles.")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframes", nargs="+", choices=DEFAULT_TIMEFRAMES, default=list(DEFAULT_TIMEFRAMES))
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--output", type=Path, help="Optional path for the JSON AgentReport collection")
    args = parser.parse_args()

    store = ParquetCandleStore(args.data_dir)
    agent = MarketIntelligenceAgent()
    reports = {}
    for timeframe in args.timeframes:
        candles = store.read(args.symbol, timeframe)
        if candles.empty:
            parser.error(f"No stored candles for {args.symbol} {timeframe} in {args.data_dir}")
        reports[timeframe] = agent.analyze(candles, instrument=args.symbol, timeframe=timeframe).to_dict()
    rendered = json.dumps({"schema_version": 1, "reports": reports}, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
