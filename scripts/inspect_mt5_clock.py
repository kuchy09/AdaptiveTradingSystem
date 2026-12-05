"""Read-only diagnostic for MT5 quote/bar timestamps versus the host UTC clock."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import time

import MetaTrader5 as mt5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--terminal-path",
        default=r"C:\Program Files\MetaTrader 5\terminal64.exe",
    )
    parser.add_argument("--symbol", default="XAUUSD")
    args = parser.parse_args()

    if not mt5.initialize(args.terminal_path, timeout=60_000):
        print(f"MT5 initialize failed: {mt5.last_error()}")
        return 2

    try:
        now_epoch = time.time()
        tick = mt5.symbol_info_tick(args.symbol)
        rates = mt5.copy_rates_from_pos(args.symbol, mt5.TIMEFRAME_M5, 1, 1)
        if tick is None or rates is None or len(rates) != 1:
            print(f"MT5 quote/bar read failed: {mt5.last_error()}")
            return 3

        tick_epoch = tick.time_msc / 1000 if getattr(tick, "time_msc", 0) else tick.time
        bar_epoch = rates[0]["time"]
        print(f"Host UTC now:       {datetime.fromtimestamp(now_epoch, timezone.utc).isoformat()}")
        print(f"Host local now:     {datetime.now().astimezone().isoformat()}")
        print(f"MT5 tick as UTC:    {datetime.fromtimestamp(tick_epoch, timezone.utc).isoformat()}")
        print(f"MT5 M5 bar as UTC:  {datetime.fromtimestamp(bar_epoch, timezone.utc).isoformat()}")
        print(f"Tick minus host UTC: {tick_epoch - now_epoch:+.1f} seconds")
        print(f"Tick age:           {now_epoch - tick_epoch:+.1f} seconds")
        print("This reads quotes only; it does not place or modify orders.")
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
