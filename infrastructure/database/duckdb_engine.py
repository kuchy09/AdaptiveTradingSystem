"""Read-only analytical queries over Parquet candle files."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from infrastructure.data.storage import SAFE_KEY


class HistoricalQueryEngine:
    """Query the Parquet store without copying candles into another database."""

    def __init__(self, parquet_root: str | Path):
        self.parquet_root = Path(parquet_root)

    def query(self, symbol: str, timeframe: str, start: datetime | None = None, end: datetime | None = None):
        for value, label in ((symbol, "symbol"), (timeframe, "timeframe")):
            if not isinstance(value, str) or not SAFE_KEY.fullmatch(value):
                raise ValueError(f"Invalid {label}: {value!r}")
        source = self.parquet_root / f"symbol={symbol}" / f"timeframe={timeframe}" / "candles.parquet"
        if not source.is_file():
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"])
        try:
            import duckdb
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "DuckDB is installed but could not load in this environment. "
                "Check the Windows application-control policy or DuckDB runtime installation."
            ) from exc
        predicates = []
        parameters = [str(source)]
        if start is not None:
            predicates.append("time >= ?")
            parameters.append(start)
        if end is not None:
            predicates.append("time < ?")
            parameters.append(end)
        where = f" WHERE {' AND '.join(predicates)}" if predicates else ""
        sql = f"SELECT * FROM read_parquet(?) {where} ORDER BY time"
        return duckdb.execute(sql, parameters).df()
