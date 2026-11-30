"""SQLite collection checkpoints and run history."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class CollectionMetadata:
    """Track collection state without storing market candles in SQLite."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS collection_state (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    latest_candle_utc TEXT,
                    total_candles INTEGER NOT NULL DEFAULT 0,
                    last_collected_utc TEXT NOT NULL,
                    PRIMARY KEY (symbol, timeframe)
                );
                CREATE TABLE IF NOT EXISTS collection_runs (
                    id INTEGER PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    retrieved INTEGER NOT NULL,
                    added INTEGER NOT NULL,
                    total INTEGER NOT NULL,
                    completed_utc TEXT NOT NULL
                );
            """)

    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def record_collection(self, symbol: str, timeframe: str, latest_candle, retrieved: int, added: int, total: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        latest = latest_candle.isoformat() if latest_candle is not None else None
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO collection_state(symbol, timeframe, latest_candle_utc, total_candles, last_collected_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe) DO UPDATE SET
                    latest_candle_utc=excluded.latest_candle_utc,
                    total_candles=excluded.total_candles,
                    last_collected_utc=excluded.last_collected_utc
            """, (symbol, timeframe, latest, total, now))
            connection.execute("""
                INSERT INTO collection_runs(symbol, timeframe, retrieved, added, total, completed_utc)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (symbol, timeframe, retrieved, added, total, now))

    def get_state(self, symbol: str, timeframe: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM collection_state WHERE symbol=? AND timeframe=?",
                (symbol, timeframe),
            ).fetchone()
        return dict(row) if row else None

    def get_runs(self, symbol: str, timeframe: str) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM collection_runs WHERE symbol=? AND timeframe=? ORDER BY id",
                (symbol, timeframe),
            ).fetchall()
        return [dict(row) for row in rows]
