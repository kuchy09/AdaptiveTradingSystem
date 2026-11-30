
import MetaTrader5 as mt5
from datetime import datetime, timezone

SYMBOL = "XAUUSD"

def main():
    print("Connecting to MetaTrader 5...")

    if not mt5.initialize():
        print("MT5 initialization failed:", mt5.last_error())
        return

    try:
        print("\n--- TERMINAL ---")
        print("Version:", mt5.version())

        terminal = mt5.terminal_info()
        account = mt5.account_info()

        if terminal is None or account is None:
            print("Unable to retrieve account or terminal information.")
            print(mt5.last_error())
            return

        print("Connected:", terminal.connected)

        print("\n--- ACCOUNT ---")
        print("Server:", account.server)
        print("Currency:", account.currency)
        print("Trade mode:", account.trade_mode)

        print("\n--- GOLD SYMBOLS ---")
        symbols = mt5.symbols_get()

        if symbols is None:
            print("Symbol discovery failed:", mt5.last_error())
            return

        gold_symbols = [
            s.name for s in symbols
            if "XAU" in s.name.upper()
            or "GOLD" in s.name.upper()
        ]

        for name in gold_symbols[:30]:
            print(name)

        if not mt5.symbol_select(SYMBOL, True):
            print("Could not select", SYMBOL)
            print(mt5.last_error())
            return

        info = mt5.symbol_info(SYMBOL)
        tick = mt5.symbol_info_tick(SYMBOL)

        if info is None or tick is None:
            print("Symbol data unavailable:", mt5.last_error())
            return

        print("\n--- GOLD MARKET ---")
        print("Symbol:", info.name)
        print("Digits:", info.digits)
        print("Point:", info.point)
        print("Spread:", info.spread)
        print("Bid:", tick.bid)
        print("Ask:", tick.ask)

        print("\n--- LAST 10 COMPLETED H1 CANDLES ---")

        rates = mt5.copy_rates_from_pos(
            SYMBOL,
            mt5.TIMEFRAME_H1,
            1,
            10
        )

        if rates is None or len(rates) == 0:
            print("Historical data unavailable:", mt5.last_error())
            return

        for candle in rates:
            candle_time = datetime.fromtimestamp(
                int(candle["time"]), tz=timezone.utc
            )

            print(
                candle_time,
                "Open:", candle["open"],
                "High:", candle["high"],
                "Low:", candle["low"],
                "Close:", candle["close"],
                "Volume:", candle["tick_volume"]
            )

        print("\nMT5 READ-ONLY CONNECTION TEST PASSED.")

    finally:
        mt5.shutdown()
        print("\nMT5 connection closed.")

if __name__ == "__main__":
    main()
