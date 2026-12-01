"""CLI entry point: python -m infrastructure.data.collect_history"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from infrastructure.data.collector import DEFAULT_TIMEFRAMES, HistoricalDataCollector
from infrastructure.data.quality import summarize_data_quality
from infrastructure.data.storage import ParquetCandleStore
from infrastructure.database.metadata import CollectionMetadata
from infrastructure.mt5_connector import MT5Connector


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect completed MT5 candles into Parquet (read-only).")
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframes", nargs="+", choices=DEFAULT_TIMEFRAMES, default=list(DEFAULT_TIMEFRAMES))
    parser.add_argument("--count", type=int, default=1000, help="Completed candles per timeframe")
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--terminal-path", help="Optional path to the MT5 terminal executable")
    parser.add_argument("--mt5-timeout", type=int, default=60_000, help="MT5 connection timeout in milliseconds (default: 60000)")
    parser.add_argument("--verify-repeat", action="store_true", help="Collect twice and verify the second upsert adds no rows")
    parser.add_argument("--quality-report", action="store_true", help="Print a JSON quality summary for each collected dataset")
    parser.add_argument("--sessions-file", type=Path, help="JSON session schedule; defaults to the configured XAUUSD calendar when available")
    args = parser.parse_args()
    session_path = args.sessions_file
    if session_path is None and args.symbol.upper() == "XAUUSD":
        default_schedule = Path("config/market_sessions_xauusd.json")
        if default_schedule.is_file():
            session_path = default_schedule
    session_schedule = None
    if session_path:
        with session_path.open(encoding="utf-8-sig") as schedule_file:
            session_schedule = json.load(schedule_file)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    store = ParquetCandleStore(args.data_dir)
    metadata = CollectionMetadata(args.data_dir.parent / "metadata.sqlite3")
    with MT5Connector(terminal_path=args.terminal_path, timeout=args.mt5_timeout) as connector:
        collector = HistoricalDataCollector(connector, store, args.symbol, metadata)
        results = []
        for timeframe in args.timeframes:
            if args.verify_repeat:
                verification = collector.verify_repeat(timeframe, args.count)
                results.append(verification["first"])
                print(f"{timeframe}: repeat_verification={'passed' if verification['passed'] else 'FAILED'}; second_added={verification['repeat']['added']}")
                if not verification["passed"]:
                    raise RuntimeError(f"Repeat collection verification failed for {timeframe}")
            else:
                results.append(collector.collect(timeframe, args.count))
    for result in results:
        print("{symbol} {timeframe}: retrieved={retrieved}, added={added}, stored={total}".format(**result))
        if args.quality_report:
            report = summarize_data_quality(
                store.read(args.symbol, result["timeframe"]), result["timeframe"],
                session_schedule=session_schedule,
            )
            print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
