"""Plan or retrieve scheduled-open candle gaps from Twelve Data."""

from __future__ import annotations

import argparse
import json

from infrastructure.data.backfill_agent import BackfillError, DEFAULT_TIMEFRAMES, GapBackfillAgent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeframes", nargs="+", choices=DEFAULT_TIMEFRAMES, default=list(DEFAULT_TIMEFRAMES))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--sessions-file", default="config/market_sessions_xauusd.json")
    parser.add_argument("--output-dir", default="data/external/backfill")
    parser.add_argument("--price-tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Make explicit Twelve Data API requests; may consume account credits.",
    )
    args = parser.parse_args()

    try:
        agent = GapBackfillAgent(
            data_dir=args.data_dir,
            sessions_file=args.sessions_file,
            output_dir=args.output_dir,
            price_tolerance=args.price_tolerance,
        )
        report = agent.run(timeframes=args.timeframes, fetch=args.fetch)
    except (BackfillError, OSError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
