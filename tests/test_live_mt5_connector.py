
import logging

from infrastructure.mt5_connector import MT5Connector


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

SYMBOL = "XAUUSD"


def main():
    with MT5Connector() as connector:

        print("\n--- TERMINAL STATUS ---")
        print(connector.get_terminal_status())

        print("\n--- ACCOUNT STATUS ---")
        print(connector.get_account_status())

        print("\n--- GOLD SYMBOLS ---")
        print(connector.discover_gold_symbols())

        print("\n--- SYMBOL METADATA ---")
        print(connector.select_symbol(SYMBOL))

        print("\n--- LIVE TICK ---")
        print(connector.get_tick(SYMBOL))

        print("\n--- H1 CANDLES ---")
        candles = connector.get_candles(
            symbol=SYMBOL,
            timeframe="H1",
            count=20,
            start_pos=1,
        )

        print(candles.tail(10).to_string(index=False))

        print("\n--- H4 CANDLES ---")
        h4 = connector.get_candles(
            symbol=SYMBOL,
            timeframe="H4",
            count=10,
            start_pos=1,
        )

        print(h4.tail(5).to_string(index=False))

        print("\nREAD-ONLY CONNECTOR TEST PASSED.")


if __name__ == "__main__":
    main()
