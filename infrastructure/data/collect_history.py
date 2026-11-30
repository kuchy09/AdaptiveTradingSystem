"""CLI entry point: python -m infrastructure.data.collect_history"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from infrastructure.data.collector import DEFAULT_TIMEFRAMES, HistoricalDataCollector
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
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    store = ParquetCandleStore(args.data_dir)
    metadata = CollectionMetadata(args.data_dir.parent / "metadata.sqlite3")
    with MT5Connector(terminal_path=args.terminal_path) as connector:
        results = HistoricalDataCollector(connector, store, args.symbol, metadata).collect_all(args.count, args.timeframes)
    for result in results:
        print("{symbol} {timeframe}: retrieved={retrieved}, added={added}, stored={total}".format(**result))


if __name__ == "__main__":
    main()
