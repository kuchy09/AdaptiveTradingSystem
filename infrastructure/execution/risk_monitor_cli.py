"""Continuously sample demo-account equity and stop-defined open exposure."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from infrastructure.execution.portfolio_risk import MT5PortfolioRiskSource, RiskStateStore
from infrastructure.mt5_connector import MT5Connector


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-path", required=True)
    parser.add_argument("--store", default="data/execution/risk_state.sqlite3")
    parser.add_argument("--interval-seconds", type=int, default=30)
    parser.add_argument("--timezone", default="Africa/Nairobi")
    args = parser.parse_args(argv)
    if not 5 <= args.interval_seconds <= 60:
        parser.error("--interval-seconds must be between 5 and 60 for trusted sampling")
    connector = MT5Connector(terminal_path=args.terminal_path)
    try:
        connector.connect()
        account = connector.get_account_status()
        if account["trade_mode"] != 0:
            raise RuntimeError("Risk monitor is restricted to an MT5 demo account")
        source = MT5PortfolioRiskSource(
            connector, RiskStateStore(args.store, timezone_name=args.timezone,
                                      max_sample_gap_seconds=args.interval_seconds * 2 + 5))
        print("Monitoring demo portfolio risk; Ctrl+C stops monitoring. No orders are sent.", flush=True)
        while True:
            snapshot = source.snapshot(now=datetime.now(timezone.utc))
            print({"time_utc": datetime.now(timezone.utc).isoformat(),
                   "equity": round(snapshot["equity"], 2),
                   "open_risk_fraction": round(snapshot["open_risk_fraction"], 6),
                   "positions": snapshot["open_positions"],
                   "unresolved_positions": snapshot["unresolved_positions"],
                   "baseline_trusted": snapshot["trusted"],
                   "reason": snapshot["reason"]}, flush=True)
            time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        print("Risk monitoring stopped.", flush=True)
    finally:
        connector.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
