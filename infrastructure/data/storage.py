"""Append and query deduplicated Parquet candle datasets."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from infrastructure.data.validator import validate_candles


SAFE_KEY = re.compile(r"^[A-Za-z0-9_.-]+$")


class ParquetCandleStore:
    """Store one Parquet file per symbol/timeframe pair."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, symbol: str, timeframe: str) -> Path:
        for value, label in ((symbol, "symbol"), (timeframe, "timeframe")):
            if not isinstance(value, str) or not SAFE_KEY.fullmatch(value):
                raise ValueError(f"Invalid {label}: {value!r}")
        return self.root / f"symbol={symbol}" / f"timeframe={timeframe}" / "candles.parquet"

    def read(self, symbol: str, timeframe: str) -> pd.DataFrame:
        path = self._path(symbol, timeframe)
        if not path.exists():
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"])
        return validate_candles(pd.read_parquet(path))

    def upsert(self, symbol: str, timeframe: str, candles: pd.DataFrame) -> int:
        """Merge candles by UTC open time; return number of newly added rows."""
        path = self._path(symbol, timeframe)
        incoming = validate_candles(candles)
        existing = self.read(symbol, timeframe)
        old_times = set(existing.time) if not existing.empty else set()
        merged = pd.concat([existing, incoming], ignore_index=True)
        merged = merged.drop_duplicates(subset="time", keep="last").sort_values("time", kind="stable")
        merged = validate_candles(merged)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".parquet.tmp")
        try:
            merged.to_parquet(temporary, index=False, engine="pyarrow")
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return len(set(incoming.time) - old_times)
