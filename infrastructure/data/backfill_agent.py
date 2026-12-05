"""Retrieve scheduled-open candle gaps from an authorized external data API.

External candles are kept in a separate candidate store. This agent never
merges a third-party feed into the primary MT5 dataset.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from infrastructure.data.quality import TIMEFRAME_MINUTES, summarize_data_quality
from infrastructure.data.storage import ParquetCandleStore


TWELVE_DATA_INTERVALS = {
    "M5": "5min",
    "M15": "15min",
    "M30": "30min",
    "H1": "1h",
    "H4": "4h",
}
DEFAULT_TIMEFRAMES = tuple(TWELVE_DATA_INTERVALS)
TWELVE_DATA_ENDPOINT = "https://api.twelvedata.com/time_series"


class BackfillError(RuntimeError):
    """Raised when a provider response cannot be safely used."""


def _load_api_key() -> str | None:
    value = os.getenv("TWELVEDATA_API_KEY")
    if value:
        return value.strip()
    env_path = Path(__file__).resolve().parents[2] / ".env"
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, separator, raw = line.partition("=")
            if separator and key.strip() == "TWELVEDATA_API_KEY":
                value = raw.strip().strip('"').strip("'")
                if value:
                    return value
    except OSError:
        pass
    return None


class TwelveDataHistoricalSource:
    """Read historical OHLC bars through Twelve Data's official REST API."""

    def __init__(self, api_key: str | None = None, *, timeout: int = 20):
        self.api_key = api_key or _load_api_key()
        self.timeout = timeout

    def fetch(self, *, symbol: str, interval: str, start: pd.Timestamp,
              end_exclusive: pd.Timestamp) -> tuple[pd.DataFrame, str]:
        if not self.api_key:
            raise BackfillError("TWELVEDATA_API_KEY is not configured in .env or the process environment")
        if end_exclusive <= start:
            raise ValueError("Backfill interval end must be after its start")

        query = urlencode({
            "symbol": symbol,
            "interval": interval,
            "start_date": start.strftime("%Y-%m-%dT%H:%M:%S"),
            "end_date": end_exclusive.strftime("%Y-%m-%dT%H:%M:%S"),
            "timezone": "UTC",
        })
        request = Request(
            f"{TWELVE_DATA_ENDPOINT}?{query}",
            headers={"Authorization": f"apikey {self.api_key}", "User-Agent": "AdaptiveTradingSystem/1.0"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read(4_000_001))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            # Do not include the request headers or API key in raised errors.
            raise BackfillError(f"Twelve Data request failed: {type(exc).__name__}") from exc
        if not isinstance(payload, dict):
            raise BackfillError("Twelve Data returned an unexpected response")
        if payload.get("status") == "error" or not isinstance(payload.get("values"), list):
            message = payload.get("message", "no time-series data returned")
            raise BackfillError(f"Twelve Data response: {message}")

        values = payload["values"]
        frame = pd.DataFrame(values)
        if frame.empty:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "provider_volume"]), str(
                payload.get("meta", {}).get("symbol", symbol)
            )
        required = {"datetime", "open", "high", "low", "close"}
        if required - set(frame.columns):
            raise BackfillError("Twelve Data response is missing required OHLC fields")
        frame["time"] = pd.to_datetime(frame.pop("datetime"), utc=True, errors="coerce")
        for column in ("open", "high", "low", "close"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        volume = frame.pop("volume") if "volume" in frame.columns else pd.Series(float("nan"), index=frame.index)
        frame["provider_volume"] = pd.to_numeric(volume, errors="coerce").astype("float64")
        frame = frame[["time", "open", "high", "low", "close", "provider_volume"]]
        if frame[["time", "open", "high", "low", "close"]].isna().any().any():
            raise BackfillError("Twelve Data response contains invalid timestamps or OHLC values")
        if frame["time"].duplicated().any():
            raise BackfillError("Twelve Data response contains duplicate bar timestamps")
        invalid_ohlc = (
            (frame.high < frame.low) | (frame.high < frame.open)
            | (frame.high < frame.close) | (frame.low > frame.open)
            | (frame.low > frame.close)
        )
        if invalid_ohlc.any():
            raise BackfillError("Twelve Data response contains invalid OHLC relationships")
        frame = frame.sort_values("time", kind="stable").reset_index(drop=True)
        frame = frame[(frame.time >= start) & (frame.time < end_exclusive)].reset_index(drop=True)
        source_symbol = str(payload.get("meta", {}).get("symbol", symbol))
        return frame, source_symbol


class GapBackfillAgent:
    """Find scheduled-open holes and stage matching external bars for review."""

    def __init__(self, *, data_dir="data/historical", sessions_file="config/market_sessions_xauusd.json",
                 output_dir="data/external/backfill", provider=None, price_tolerance=1e-8):
        self.store = ParquetCandleStore(data_dir)
        self.sessions_file = Path(sessions_file)
        self.output_dir = Path(output_dir)
        self.provider = provider or TwelveDataHistoricalSource()
        if price_tolerance < 0:
            raise ValueError("price_tolerance cannot be negative")
        self.price_tolerance = float(price_tolerance)
        with self.sessions_file.open(encoding="utf-8-sig") as schedule_file:
            self.schedule = json.load(schedule_file)

    def run(self, *, timeframes=DEFAULT_TIMEFRAMES, fetch=False) -> dict:
        results = {}
        for timeframe in timeframes:
            if timeframe not in TWELVE_DATA_INTERVALS:
                raise ValueError(f"Unsupported timeframe: {timeframe}")
            result = self._run_timeframe(timeframe, fetch=fetch)
            results[timeframe] = result
        return {
            "provider": "Twelve Data",
            "symbol": "XAU/USD",
            "read_only_source": True,
            "primary_mt5_store_modified": False,
            "timeframes": results,
        }

    def _run_timeframe(self, timeframe: str, *, fetch: bool) -> dict:
        mt5_frame = self.store.read("XAUUSD", timeframe)
        quality = summarize_data_quality(mt5_frame, timeframe, session_schedule=self.schedule)
        interval = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
        missing_times = set()
        for gap in quality["gaps"]:
            for segment in gap["missing_intervals"]:
                if segment["session_status"] != "scheduled_open":
                    continue
                missing_times.update(pd.date_range(
                    pd.Timestamp(segment["from_utc"]),
                    pd.Timestamp(segment["to_utc_exclusive"]),
                    freq=interval,
                    inclusive="left",
                ))

        base = {
            "mt5_candles": quality["candle_count"],
            "scheduled_open_missing_slots": len(missing_times),
            "scheduled_closed_missing_slots": quality["slots_during_closed_sessions"],
            "fetch_performed": False,
            "candidate_rows": 0,
            "primary_store_modified": False,
        }
        if not missing_times:
            return {**base, "status": "no_scheduled_open_gaps"}
        if not fetch:
            starts = sorted(missing_times)
            return {
                **base,
                "status": "dry_run",
                "requested_from_utc": starts[0].isoformat(),
                "requested_to_utc_exclusive": (starts[-1] + interval).isoformat(),
                "api_requests_planned": 1,
            }

        starts = sorted(missing_times)
        start = starts[0]
        end_exclusive = starts[-1] + interval
        provider_frame, provider_symbol = self.provider.fetch(
            symbol="XAU/USD",
            interval=TWELVE_DATA_INTERVALS[timeframe],
            start=start,
            end_exclusive=end_exclusive,
        )
        provider_by_time = provider_frame.set_index("time", drop=False)
        found_times = sorted(missing_times.intersection(set(provider_by_time.index)))
        absent_from_provider = sorted(missing_times.difference(set(provider_by_time.index)))
        candidate = provider_by_time.loc[found_times].reset_index(drop=True) if found_times else provider_frame.iloc[0:0].copy()

        overlap = mt5_frame.merge(provider_frame, on="time", suffixes=("_mt5", "_external"), how="inner")
        if overlap.empty:
            overlap_match_count = overlap_mismatch_count = None
            feed_comparison = "not_comparable_no_overlap"
        else:
            differences = pd.DataFrame({
                column: (overlap[f"{column}_mt5"] - overlap[f"{column}_external"]).abs()
                for column in ("open", "high", "low", "close")
            })
            row_difference = differences.max(axis=1)
            overlap_match_count = int((row_difference <= self.price_tolerance).sum())
            overlap_mismatch_count = int((row_difference > self.price_tolerance).sum())
            feed_comparison = "overlap_ohlc_match" if overlap_mismatch_count == 0 else "overlap_ohlc_differs"

        output_path = self.output_dir / f"provider=twelve_data/symbol=XAUUSD/timeframe={timeframe}/candidate.parquet"
        report_path = output_path.with_suffix(".report.json")
        candidate = candidate.copy()
        candidate["source_platform"] = "Twelve Data"
        candidate["source_symbol"] = provider_symbol
        candidate["timeframe"] = timeframe
        if not candidate.empty:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            candidate.to_parquet(output_path, index=False)

        result = {
            **base,
            "status": "fetched_candidate",
            "fetch_performed": True,
            "requested_from_utc": start.isoformat(),
            "requested_to_utc_exclusive": end_exclusive.isoformat(),
            "api_requests_made": 1,
            "provider_rows_returned": len(provider_frame),
            "candidate_rows": len(candidate),
            "expected_slots_not_returned": len(absent_from_provider),
            "expected_missing_utc_not_returned": [stamp.isoformat() for stamp in absent_from_provider],
            "overlap_rows_compared": len(overlap),
            "overlap_ohlc_matches": overlap_match_count,
            "overlap_ohlc_mismatches": overlap_mismatch_count,
            "feed_comparison": feed_comparison,
            "candidate_path": str(output_path) if not candidate.empty else None,
            "report_path": str(report_path),
            "merge_status": "separate candidate only; manual review required",
            "provider_volume_is_not_mapped_to_mt5_volume_fields": True,
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
