"""Seed verified portfolio baselines before any demo execution is armed."""

from __future__ import annotations

import argparse

from infrastructure.execution.portfolio_risk import RiskStateStore, account_fingerprint
from infrastructure.mt5_connector import MT5Connector, mt5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-path", required=True)
    parser.add_argument("--peak-equity", required=True, type=float,
                        help="Verified account equity high-water mark from broker records")
    parser.add_argument("--daily-start-equity", required=True, type=float,
                        help="Verified equity at start of today's Africa/Nairobi calendar day")
    parser.add_argument("--source-note", required=True,
                        help="Short note describing the broker record used to verify the values")
    parser.add_argument("--store", default="data/execution/risk_state.sqlite3")
    parser.add_argument("--timezone", default="Africa/Nairobi")
    args = parser.parse_args(argv)
    connector = MT5Connector(terminal_path=args.terminal_path)
    try:
        connector.connect()
        account = mt5.account_info()
        if account is None:
            raise RuntimeError("MT5 did not provide an account snapshot")
        if account.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError("Risk baseline seed is restricted to a verified demo account")
        print(f"Current demo equity: {float(account.equity):.2f} {account.currency}")
        print("Peak and daily-start values must be verified from the account's records.")
        if input("Type SEED VERIFIED BASELINE to continue: ").strip() != "SEED VERIFIED BASELINE":
            print("Cancelled; no risk baseline was written.")
            return 2
        store = RiskStateStore(args.store, timezone_name=args.timezone)
        store.seed(account_key=account_fingerprint(account.server, account.login),
                   peak_equity=args.peak_equity, daily_start_equity=args.daily_start_equity,
                   current_equity=float(account.equity), source_note=args.source_note,
                   operator_confirmed=True)
        print("Verified risk baseline stored locally. No order was sent.")
        return 0
    finally:
        connector.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
