"""Prepare a provenance-preserving TradingView CSV backfill candidate.

The candidate is stored separately from MT5 history. It is never merged into
the primary candle store automatically.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from infrastructure.data.quality import TIMEFRAME_MINUTES, summarize_data_quality
from infrastructure.data.storage import ParquetCandleStore


TIME_COLUMNS = ("time", "date", "datetime", "timestamp")
PRICE_COLUMNS = ("open", "high", "low", "close")


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {column: str(column).strip().lower().replace(" ", "_") for column in frame.columns}
    result = frame.rename(columns=renamed)
    time_column = next((name for name in TIME_COLUMNS if name in result.columns), None)
    missing = set(PRICE_COLUMNS) - set(result.columns)
    if time_column is None or missing:
        raise ValueError(
            "CSV must contain a time/date column and open, high, low, close columns; "
            f"missing={sorted(missing)}, time_column_found={time_column is not None}."
        )
    return result.rename(columns={time_column: "time"})


def _utc_times(values: pd.Series, naive_timezone: str | None) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        scale = "ms" if numeric.abs().median() >= 1_000_000_000_000 else "s"
        return pd.to_datetime(numeric, unit=scale, utc=True, errors="coerce")

    try:
        tz = ZoneInfo(naive_timezone) if naive_timezone else None
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError(f"Invalid --naive-timezone value: {naive_timezone!r}") from exc

    converted = []
    for raw in values:
        try:
            stamp = pd.Timestamp(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timestamp in TradingView CSV: {raw!r}") from exc
        if pd.isna(stamp):
            raise ValueError(f"Invalid timestamp in TradingView CSV: {raw!r}")
        if stamp.tzinfo is None:
            if tz is None:
                raise ValueError(
                    "CSV timestamps have no timezone. Export the chart in UTC, or pass "
                    "--naive-timezone with the chart's displayed timezone."
                )
            stamp = stamp.tz_localize(tz, ambiguous="raise", nonexistent="raise")
        converted.append(stamp.tz_convert("UTC"))
    return pd.Series(pd.DatetimeIndex(converted), index=values.index)


def _load_tradingview_csv(path: Path, naive_timezone: str | None) -> pd.DataFrame:
    frame = _normalize_columns(pd.read_csv(path))
    frame["time"] = _utc_times(frame["time"], naive_timezone)
    for column in PRICE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "volume" in frame.columns:
        frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    else:
        frame["volume"] = pd.NA
    if frame[list(PRICE_COLUMNS)].isna().any().any() or frame["time"].isna().any():
        raise ValueError("CSV contains invalid timestamps or OHLC prices.")
    if (frame[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("CSV contains non-positive OHLC prices.")
    invalid_ohlc = (
        (frame.high < frame.low) | (frame.high < frame.open)
        | (frame.high < frame.close) | (frame.low > frame.open)
        | (frame.low > frame.close)
    )
    if invalid_ohlc.any():
        raise ValueError("CSV contains invalid OHLC relationships.")
    if frame["time"].duplicated().any():
        raise ValueError("CSV contains duplicate timestamps; resolve them before import.")
    return frame.sort_values("time", kind="stable").reset_index(drop=True)


def _expected_open_gap_times(mt5_frame: pd.DataFrame, timeframe: str, schedule: dict) -> set[pd.Timestamp]:
    quality = summarize_data_quality(mt5_frame, timeframe, session_schedule=schedule)
    interval = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    expected = set()
    for gap in quality["gaps"]:
        for segment in gap["missing_intervals"]:
            if segment["session_status"] != "scheduled_open":
                continue
            expected.update(pd.date_range(
                pd.Timestamp(segment["from_utc"]),
                pd.Timestamp(segment["to_utc_exclusive"]),
                freq=interval,
                inclusive="left",
            ))
    return expected


def _alignment_issues(frame: pd.DataFrame, timeframe: str) -> int:
    interval = TIMEFRAME_MINUTES[timeframe]
    return int(((frame.time.dt.second != 0) | (frame.time.dt.microsecond != 0)
                | ((frame.time.dt.minute * 60 + frame.time.dt.second) % (interval * 60) != 0)).sum())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="TradingView chart-data CSV export")
    parser.add_argument("--source-ticker", required=True, help="Exact TradingView ticker shown on the chart, e.g. PEPPERSTONE:XAUUSD")
    parser.add_argument("--timeframe", required=True, choices=TIMEFRAME_MINUTES)
    parser.add_argument("--naive-timezone", help="Timezone of CSV timestamps if they do not include an offset; prefer exporting UTC")
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--sessions-file", type=Path, default=Path("config/market_sessions_xauusd.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/external/tradingview_backfill"))
    parser.add_argument("--price-tolerance", type=float, default=1e-8)
    args = parser.parse_args()

    if not args.source_ticker.strip():
        parser.error("--source-ticker cannot be empty")
    if args.price_tolerance < 0:
        parser.error("--price-tolerance cannot be negative")

    with args.sessions_file.open(encoding="utf-8-sig") as schedule_file:
        schedule = json.load(schedule_file)
    tv = _load_tradingview_csv(args.csv, args.naive_timezone)
    mt5_frame = ParquetCandleStore(args.data_dir).read("XAUUSD", args.timeframe)
    expected = _expected_open_gap_times(mt5_frame, args.timeframe, schedule)

    tv_by_time = tv.set_index("time", drop=False)
    present = sorted(expected.intersection(set(tv_by_time.index)))
    missing_from_export = sorted(expected.difference(set(tv_by_time.index)))
    candidates = tv_by_time.loc[present].reset_index(drop=True) if present else tv.iloc[0:0].copy()

    overlap = mt5_frame.merge(tv, on="time", suffixes=("_mt5", "_tv"), how="inner")
    if overlap.empty:
        overlap_matches = None
        overlap_mismatches = None
        max_ohlc_difference = None
    else:
        differences = pd.DataFrame({
            column: (overlap[f"{column}_mt5"] - overlap[f"{column}_tv"]).abs()
            for column in PRICE_COLUMNS
        })
        row_differences = differences.max(axis=1)
        overlap_matches = int((row_differences <= args.price_tolerance).sum())
        overlap_mismatches = int((row_differences > args.price_tolerance).sum())
        max_ohlc_difference = float(row_differences.max())

    alignment_issues = _alignment_issues(tv, args.timeframe)
    source_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.source_ticker.strip())
    output_path = args.output_dir / f"{source_slug}_{args.timeframe}_candidate.parquet"
    report_path = output_path.with_suffix(".report.json")
    candidates = candidates.copy()
    candidates["source_platform"] = "TradingView"
    candidates["source_ticker"] = args.source_ticker.strip()
    candidates["timeframe"] = args.timeframe
    if not candidates.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        candidates.to_parquet(output_path, index=False)

    report = {
        "source_platform": "TradingView",
        "source_ticker": args.source_ticker.strip(),
        "timeframe": args.timeframe,
        "timestamp_timezone": "UTC",
        "input_csv_rows": len(tv),
        "expected_missing_open_slots": len(expected),
        "candidate_rows_found": len(present),
        "expected_slots_not_in_export": len(missing_from_export),
        "timestamp_alignment_issues": alignment_issues,
        "overlap_rows_compared": len(overlap),
        "overlap_ohlc_matches": overlap_matches,
        "overlap_ohlc_mismatches": overlap_mismatches,
        "max_absolute_ohlc_difference": max_ohlc_difference,
        "primary_mt5_store_modified": False,
        "candidate_path": str(output_path) if present else None,
        "report_path": str(report_path),
        "merge_status": "candidate_only; manual review required",
        "missing_expected_utc": [stamp.isoformat() for stamp in missing_from_export],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
