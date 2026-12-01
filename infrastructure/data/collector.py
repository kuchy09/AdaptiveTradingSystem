"""Read-only historical candle collection orchestration."""

from __future__ import annotations

from infrastructure.data.storage import ParquetCandleStore
from infrastructure.data.validator import validate_candles


DEFAULT_TIMEFRAMES = ("M5", "M15", "M30", "H1", "H4")


class HistoricalDataCollector:
    """Collect completed candles through an MT5Connector-compatible object."""

    def __init__(self, connector, store: ParquetCandleStore, symbol: str = "XAUUSD", metadata=None):
        if not symbol or not isinstance(symbol, str):
            raise ValueError("symbol must be a non-empty string")
        self.connector = connector
        self.store = store
        self.symbol = symbol
        self.metadata = metadata

    def collect(self, timeframe: str, count: int = 1000) -> dict:
        if timeframe not in DEFAULT_TIMEFRAMES:
            raise ValueError(f"Unsupported collection timeframe: {timeframe}")
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        candles = validate_candles(self.connector.get_candles(
            symbol=self.symbol, timeframe=timeframe, count=count, start_pos=1,
        ))
        added = self.store.upsert(self.symbol, timeframe, candles)
        stored = self.store.read(self.symbol, timeframe)
        result = {"symbol": self.symbol, "timeframe": timeframe, "retrieved": len(candles), "added": added, "total": len(stored)}
        if self.metadata is not None:
            latest = stored.time.max() if not stored.empty else None
            self.metadata.record_collection(self.symbol, timeframe, latest, result["retrieved"], added, result["total"])
        return result

    def collect_all(self, count: int = 1000, timeframes=DEFAULT_TIMEFRAMES) -> list[dict]:
        return [self.collect(timeframe, count=count) for timeframe in timeframes]

    def verify_repeat(self, timeframe: str, count: int = 1000) -> dict:
        """Collect twice and verify the second upsert adds no duplicate rows."""
        first = self.collect(timeframe, count=count)
        after_first = self.store.read(self.symbol, timeframe)
        second = self.collect(timeframe, count=count)
        after_repeat = self.store.read(self.symbol, timeframe)
        unchanged = after_first.equals(after_repeat)
        passed = second["added"] == 0 and second["total"] == first["total"] and unchanged
        return {
            "timeframe": timeframe,
            "first": first,
            "repeat": second,
            "dataset_unchanged": unchanged,
            "passed": passed,
        }
