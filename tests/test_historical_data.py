from __future__ import annotations

import pandas as pd
import pytest

from infrastructure.data.collector import HistoricalDataCollector
from infrastructure.data.quality import summarize_data_quality
from infrastructure.data.storage import ParquetCandleStore
from infrastructure.data.validator import validate_candles
from infrastructure.database.duckdb_engine import HistoricalQueryEngine
from infrastructure.database.metadata import CollectionMetadata


def sample_frame(times=("2026-01-01T00:00:00Z", "2026-01-01T00:05:00Z")):
    return pd.DataFrame({
        "time": list(times), "open": [10.0] * len(times), "high": [12.0] * len(times),
        "low": [9.0] * len(times), "close": [11.0] * len(times),
        "tick_volume": [100] * len(times), "spread": [2] * len(times), "real_volume": [0] * len(times),
    })


def test_validator_sorts_and_keeps_utc():
    result = validate_candles(sample_frame(("2026-01-01T00:05:00Z", "2026-01-01T00:00:00Z")))
    assert result.time.is_monotonic_increasing
    assert str(result.time.dt.tz) == "UTC"


def test_validator_rejects_invalid_ohlc():
    frame = sample_frame()
    frame.loc[0, "high"] = 8
    with pytest.raises(ValueError, match="OHLC"):
        validate_candles(frame)


def test_store_deduplicates_and_updates_existing_candle(tmp_path):
    store = ParquetCandleStore(tmp_path)
    assert store.upsert("XAUUSD", "M5", sample_frame()) == 2
    revised = sample_frame(("2026-01-01T00:05:00Z",))
    revised.loc[0, "close"] = 11.5
    assert store.upsert("XAUUSD", "M5", revised) == 0
    actual = store.read("XAUUSD", "M5")
    assert len(actual) == 2
    assert actual.iloc[-1].close == 11.5


def test_collector_requests_completed_candles_and_is_idempotent(tmp_path):
    class FakeConnector:
        calls = []

        def get_candles(self, **kwargs):
            self.calls.append(kwargs)
            return sample_frame()

    connector = FakeConnector()
    collector = HistoricalDataCollector(connector, ParquetCandleStore(tmp_path))
    first = collector.collect("M5", count=2)
    again = collector.collect("M5", count=2)
    assert first["added"] == 2
    assert again["added"] == 0
    assert connector.calls[0]["start_pos"] == 1
    assert connector.calls[0]["symbol"] == "XAUUSD"


def test_collector_rejects_unknown_timeframe(tmp_path):
    collector = HistoricalDataCollector(object(), ParquetCandleStore(tmp_path))
    with pytest.raises(ValueError, match="Unsupported"):
        collector.collect("M1")


def test_collector_records_sqlite_state_and_run_history(tmp_path):
    metadata = CollectionMetadata(tmp_path / "metadata.sqlite3")

    class FakeConnector:
        def get_candles(self, **kwargs):
            return sample_frame()

    result = HistoricalDataCollector(
        FakeConnector(), ParquetCandleStore(tmp_path / "parquet"), metadata=metadata,
    ).collect("M5")
    state = metadata.get_state("XAUUSD", "M5")
    runs = metadata.get_runs("XAUUSD", "M5")
    assert result["total"] == 2
    assert state["total_candles"] == 2
    assert state["latest_candle_utc"].startswith("2026-01-01T00:05:00")
    assert len(runs) == 1 and runs[0]["added"] == 2


def test_duckdb_queries_parquet_with_time_bounds(tmp_path):
    try:
        import duckdb  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"DuckDB native extension unavailable: {exc}")
    store = ParquetCandleStore(tmp_path)
    store.upsert("XAUUSD", "M5", sample_frame())
    result = HistoricalQueryEngine(tmp_path).query(
        "XAUUSD", "M5", start=pd.Timestamp("2026-01-01T00:05:00Z").to_pydatetime(),
    )
    assert len(result) == 1
    assert result.iloc[0].time == pd.Timestamp("2026-01-01T00:05:00Z")


def test_duckdb_missing_dataset_returns_empty_frame(tmp_path):
    assert HistoricalQueryEngine(tmp_path).query("XAUUSD", "H1").empty


NAIROBI_WEEK = {
    "timezone": "Africa/Nairobi",
    "sessions": [
        {"day": day, "open": "00:00", "close": "23:59"}
        for day in ("Mon", "Tue", "Wed", "Thu", "Fri")
    ],
}


def test_quality_report_splits_weekend_closure_from_open_session_gap():
    full_weekend = sample_frame(("2026-01-02T20:55:00Z", "2026-01-04T21:00:00Z"))
    closed_report = summarize_data_quality(full_weekend, "M5", NAIROBI_WEEK)
    assert closed_report["gaps"][0]["classification"] == "likely_market_closure"
    assert closed_report["gaps"][0]["missing_slots_during_open_sessions"] == 0
    assert closed_report["gaps"][0]["slots_during_closed_sessions"] > 0

    weekend_plus_open = sample_frame(("2026-01-02T20:55:00Z", "2026-01-05T01:00:00Z"))
    mixed_report = summarize_data_quality(weekend_plus_open, "M5", NAIROBI_WEEK)
    assert mixed_report["gaps"][0]["classification"] == "mixed_closure_and_open_gap"
    assert mixed_report["gaps"][0]["missing_slots_during_open_sessions"] == 48
    assert mixed_report["gaps"][0]["slots_during_closed_sessions"] > 0


def test_quality_report_marks_weekday_gap_as_unexplained():
    frame = sample_frame(("2026-01-05T01:00:00Z", "2026-01-05T01:10:00Z"))
    report = summarize_data_quality(frame, "M5", NAIROBI_WEEK)
    assert report["gaps"][0]["classification"] == "unexplained"
    assert report["gaps"][0]["missing_slots_during_open_sessions"] == 1


def test_collector_verify_repeat_checks_second_upsert(tmp_path):
    class FakeConnector:
        def get_candles(self, **kwargs):
            return sample_frame()

    collector = HistoricalDataCollector(FakeConnector(), ParquetCandleStore(tmp_path))
    result = collector.verify_repeat("M5", count=2)
    assert result["passed"] is True
    assert result["repeat"]["added"] == 0
    assert result["dataset_unchanged"] is True
