"""CLI for analyzing a recorded JSON array of news/social records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.news import NewsSocialIntelligenceAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze sourced, timestamped news/social records.")
    parser.add_argument("--input", required=True, type=Path, help="JSON file containing an array of records")
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--max-age-hours", type=float, default=6.0)
    args = parser.parse_args()
    if args.max_age_hours <= 0:
        parser.error("--max-age-hours must be positive")
    with args.input.open(encoding="utf-8-sig") as stream:
        items = json.load(stream)
    if not isinstance(items, list):
        parser.error("input JSON must contain an array of records")
    report = NewsSocialIntelligenceAgent(max_age_seconds=int(args.max_age_hours * 3600)).analyze(
        items, instrument=args.instrument, timeframe=args.timeframe,
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
