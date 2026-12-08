
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import MetaTrader5 as mt5
import pandas as pd


logger = logging.getLogger(__name__)


class MT5ConnectionError(RuntimeError):
    """Raised when the MT5 terminal cannot be accessed."""


class MT5DataError(RuntimeError):
    """Raised when MT5 market data is unavailable or invalid."""


TIMEFRAMES = {
    "M1": mt5.TIMEFRAME_M1,
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
    "W1": mt5.TIMEFRAME_W1,
    "MN1": mt5.TIMEFRAME_MN1,
}

CANDLE_COLUMNS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
]


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> int:
    """Day of the requested weekday occurrence; Monday is zero."""
    first = datetime(year, month, 1).weekday()
    return 1 + (weekday - first) % 7 + 7 * (occurrence - 1)


def pepperstone_server_epoch_to_utc(value: float) -> datetime:
    """Convert Pepperstone's server-wall-clock epoch to UTC.

    Pepperstone documents server time as GMT+2 in US standard time and GMT+3
    during US daylight time. The connected terminal's samples are encoded as
    if those server wall-clock values were UTC, so interpret the wall time
    using the broker's seasonal offset before exposing it to UTC consumers.
    """
    server_wall = datetime.fromtimestamp(float(value), tz=timezone.utc).replace(tzinfo=None)
    dst_start = datetime(server_wall.year, 3, _nth_weekday(server_wall.year, 3, 6, 2)).date()
    dst_end = datetime(server_wall.year, 11, _nth_weekday(server_wall.year, 11, 6, 1)).date()
    offset_hours = 3 if dst_start <= server_wall.date() < dst_end else 2
    return (server_wall - timedelta(hours=offset_hours)).replace(tzinfo=timezone.utc)


def mt5_epoch_to_utc(value: float, *, server_name: str = "", mode: str | None = None) -> datetime:
    """Normalize an MT5 epoch according to explicit mode or broker identity.

    MT5's documented default is UTC. Auto mode only applies Pepperstone's
    server offset when the connected account's server name identifies it.
    Set MT5_TIMESTAMP_MODE=utc to override, or =pepperstone to force it.
    """
    selected = (mode or os.getenv("MT5_TIMESTAMP_MODE", "auto")).strip().casefold()
    if selected not in {"auto", "utc", "pepperstone"}:
        raise ValueError("MT5_TIMESTAMP_MODE must be auto, utc, or pepperstone")
    use_pepperstone = selected == "pepperstone" or (
        selected == "auto" and "pepperstone" in (server_name or "").casefold()
    )
    if use_pepperstone:
        return pepperstone_server_epoch_to_utc(value)
    return datetime.fromtimestamp(float(value), tz=timezone.utc)


class MT5Connector:
    """
    Read-only MetaTrader 5 market-data connector.

    This class intentionally contains no order-placement,
    order-modification, or position-closing methods.
    """

    def __init__(
        self,
        terminal_path: Optional[str] = None,
        timeout: int = 60_000,
    ):
        self.terminal_path = terminal_path
        self.timeout = timeout
        self.connected = False

    def _timestamp_server_name(self) -> str:
        account = mt5.account_info()
        return str(getattr(account, "server", "") or "")

    def connect(self) -> bool:
        """Initialize MT5 and verify terminal connectivity."""

        if self.connected:
            return True

        try:
            kwargs = {"timeout": self.timeout}

            if self.terminal_path:
                initialized = mt5.initialize(
                    self.terminal_path,
                    **kwargs,
                )
            else:
                initialized = mt5.initialize(**kwargs)

            if not initialized:
                error = mt5.last_error()
                if isinstance(error, tuple) and error and error[0] == -10003:
                    raise MT5ConnectionError(
                        "MT5 initialization failed (-10003: IPC initialization/connect failure). "
                        "Confirm the MT5 terminal is installed and running, pass its exact terminal64.exe "
                        "path with --terminal-path if needed, and ensure Python and MT5 have matching architecture. "
                        f"MT5 details: {error}"
                    )
                raise MT5ConnectionError(
                    f"MT5 initialization failed: {error}"
                )

            terminal = mt5.terminal_info()

            if terminal is None or not terminal.connected:
                mt5.shutdown()
                raise MT5ConnectionError(
                    "MT5 initialized, but terminal is not connected."
                )

            self.connected = True

            logger.info(
                "MT5 connected. Terminal version: %s",
                mt5.version(),
            )

            return True

        except MT5ConnectionError:
            raise

        except Exception as exc:
            raise MT5ConnectionError(
                f"Unexpected MT5 connection error: {exc}"
            ) from exc

    def disconnect(self) -> None:
        """Close the MT5 connection."""

        if self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("MT5 connection closed.")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.disconnect()

    def _require_connection(self) -> None:
        if not self.connected:
            raise MT5ConnectionError(
                "Not connected. Call connect() first."
            )

    def get_terminal_status(self) -> dict:
        """Return non-sensitive terminal information."""

        self._require_connection()

        terminal = mt5.terminal_info()

        if terminal is None:
            raise MT5ConnectionError(
                f"Cannot retrieve terminal status: {mt5.last_error()}"
            )

        return {
            "connected": terminal.connected,
            "version": mt5.version(),
            "trade_allowed": terminal.trade_allowed,
        }

    def get_account_status(self) -> dict:
        """
        Return limited account metadata.

        Account login identifiers and personal information
        are deliberately excluded.
        """

        self._require_connection()

        account = mt5.account_info()

        if account is None:
            raise MT5ConnectionError(
                f"Cannot retrieve account status: {mt5.last_error()}"
            )

        return {
            "server": account.server,
            "currency": account.currency,
            "trade_mode": account.trade_mode,
            "balance": account.balance,
            "equity": account.equity,
            "margin_free": account.margin_free,
            # An unused account has no margin denominator; represent this as a
            # finite high margin level for the project's strict finite checks.
            "margin_level": account.margin_level if account.margin > 0 else 1_000_000_000.0,
        }

    def discover_gold_symbols(self) -> list[str]:
        """Find available XAU/GOLD instruments."""

        self._require_connection()

        symbols = mt5.symbols_get()

        if symbols is None:
            raise MT5DataError(
                f"Symbol discovery failed: {mt5.last_error()}"
            )

        results = [
            symbol.name
            for symbol in symbols
            if "XAU" in symbol.name.upper()
            or "GOLD" in symbol.name.upper()
        ]

        return sorted(results)

    def select_symbol(self, symbol: str) -> dict:
        """Select a broker symbol and return its metadata."""

        self._require_connection()

        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("Symbol must be a non-empty string.")

        symbol = symbol.strip()

        if not mt5.symbol_select(symbol, True):
            raise MT5DataError(
                f"Cannot select {symbol}: {mt5.last_error()}"
            )

        info = mt5.symbol_info(symbol)

        if info is None:
            raise MT5DataError(
                f"Cannot retrieve {symbol} metadata: {mt5.last_error()}"
            )

        return {
            "name": info.name,
            "digits": info.digits,
            "point": info.point,
            "spread": info.spread,
            "volume_min": info.volume_min,
            "volume_max": info.volume_max,
            "volume_step": info.volume_step,
        }

    def get_tick(self, symbol: str) -> dict:
        """Retrieve the latest bid/ask tick."""

        self._require_connection()

        if not mt5.symbol_select(symbol, True):
            raise MT5DataError(
                f"Cannot select {symbol}: {mt5.last_error()}"
            )

        tick = mt5.symbol_info_tick(symbol)

        if tick is None:
            raise MT5DataError(
                f"Cannot retrieve tick for {symbol}: {mt5.last_error()}"
            )

        timestamp = mt5_epoch_to_utc(tick.time, server_name=self._timestamp_server_name())

        return {
            "symbol": symbol,
            "time": timestamp,
            "bid": tick.bid,
            "ask": tick.ask,
            "last": tick.last,
            "volume": tick.volume,
            "spread": round(tick.ask - tick.bid, 8),
        }

    def get_candles(
        self,
        symbol: str,
        timeframe: str = "H1",
        count: int = 500,
        start_pos: int = 1,
    ) -> pd.DataFrame:
        """
        Retrieve historical OHLCV candles.

        start_pos=1 excludes the currently forming candle.
        Timestamps are converted to UTC.

        Returns a pandas DataFrame.
        """

        self._require_connection()

        if timeframe not in TIMEFRAMES:
            raise ValueError(
                f"Unsupported timeframe: {timeframe}. "
                f"Available: {list(TIMEFRAMES)}"
            )

        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer.")

        if not isinstance(start_pos, int) or start_pos < 0:
            raise ValueError("start_pos must be a non-negative integer.")

        if not symbol or not isinstance(symbol, str):
            raise ValueError("A valid symbol is required.")

        if not mt5.symbol_select(symbol, True):
            raise MT5DataError(
                f"Cannot select {symbol}: {mt5.last_error()}"
            )

        rates = mt5.copy_rates_from_pos(
            symbol,
            TIMEFRAMES[timeframe],
            start_pos,
            count,
        )

        if rates is None or len(rates) == 0:
            raise MT5DataError(
                f"No {timeframe} candle data for {symbol}: "
                f"{mt5.last_error()}"
            )

        frame = pd.DataFrame(rates)

        missing = set(CANDLE_COLUMNS) - set(frame.columns)

        if missing:
            raise MT5DataError(
                f"MT5 returned incomplete candle data: {missing}"
            )

        frame = frame[CANDLE_COLUMNS].copy()

        server_name = self._timestamp_server_name()
        timestamp_mode = os.getenv("MT5_TIMESTAMP_MODE", "auto").strip().casefold()
        if timestamp_mode == "pepperstone" or (
            timestamp_mode == "auto" and "pepperstone" in server_name.casefold()
        ):
            frame["time"] = frame["time"].map(pepperstone_server_epoch_to_utc)
        elif timestamp_mode == "utc" or timestamp_mode == "auto":
            frame["time"] = pd.to_datetime(frame["time"], unit="s", utc=True)
        else:
            raise ValueError("MT5_TIMESTAMP_MODE must be auto, utc, or pepperstone")

        frame = frame.sort_values("time").reset_index(drop=True)

        price_columns = ["open", "high", "low", "close"]

        if frame[price_columns].isnull().any().any():
            raise MT5DataError("Candle data contains missing prices.")

        if (frame[price_columns] <= 0).any().any():
            raise MT5DataError("Candle data contains invalid prices.")

        invalid_ohlc = (
            (frame["high"] < frame["low"])
            | (frame["high"] < frame["open"])
            | (frame["high"] < frame["close"])
            | (frame["low"] > frame["open"])
            | (frame["low"] > frame["close"])
        )

        if invalid_ohlc.any():
            raise MT5DataError("Candle data failed OHLC validation.")

        logger.info(
            "Retrieved %s %s candles for %s.",
            len(frame),
            timeframe,
            symbol,
        )

        return frame
