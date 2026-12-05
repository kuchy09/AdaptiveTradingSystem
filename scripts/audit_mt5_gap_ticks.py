"""Compare scheduled-open candle gaps with read-only MT5 tick history."""

from __future__ import annotations

import argparse
import json
from datetime import timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import pandas as pd

from infrastructure.data.quality import (
    TIMEFRAME_MINUTES,
    summarize_data_quality,
)
from infrastructure.data.storage import ParquetCandleStore


def _audit_run(symbol: str, segment: dict) -> dict:
    start = pd.Timestamp(segment["from_utc"]).to_pydatetime().astimezone(timezone.utc)
    end = pd.Timestamp(segment["to_utc_exclusive"]).to_pydatetime().astimezone(timezone.utc)
    count, error = _count_ticks(symbol, start, end)
    if count is None:
        tick_result = "unavailable"
    elif count == 0:
        tick_result = "zero_ticks_returned"
    else:
        tick_result = "ticks_returned"
    return {
        "from_utc": start.isoformat(),
        "to_utc_exclusive": end.isoformat(),
        "from_local": segment["from_local"],
        "to_local_exclusive": segment["to_local_exclusive"],
        "missing_open_slots": segment["missing_slots"],
        "tick_count": count,
        "tick_result": tick_result,
        "error": error,
    }


def _count_ticks(symbol: str, start, end) -> tuple[int | None, str | None]:
    ticks = mt5.copy_ticks_range(symbol, start, end, mt5.COPY_TICKS_ALL)
    if ticks is None:
        return None, str(mt5.last_error())

    if len(ticks) == 0:
        return 0, None

    # MT5 Python tick timestamps are UTC. Restrict to the requested run so
    # the exclusive end boundary does not count a tick belonging to the next bar.
    epochs = ticks["time_msc"] / 1000.0 if "time_msc" in ticks.dtype.names else ticks["time"]
    start_epoch = start.timestamp()
    end_epoch = end.timestamp()
    return int(((epochs >= start_epoch) & (epochs < end_epoch)).sum()), None


def _audit_boundary_controls(symbol: str, timeframe: str, gap: dict, local_timezone) -> dict:
    """Check tick retrieval against the stored bars immediately bordering a gap."""
    interval = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    controls = {}
    for label, value in (("preceding_candle", gap["from_utc"]), ("following_candle", gap["to_utc"])):
        start = pd.Timestamp(value).to_pydatetime().astimezone(timezone.utc)
        end = start + interval
        count, error = _count_ticks(symbol, start, end)
        controls[label] = {
            "from_utc": start.isoformat(),
            "to_utc_exclusive": end.isoformat(),
            "from_local": start.astimezone(local_timezone).isoformat(),
            "to_local_exclusive": end.astimezone(local_timezone).isoformat(),
            "tick_count": count,
            "error": error,
        }
    counts = [entry["tick_count"] for entry in controls.values()]
    controls["tick_history_confirmed"] = any(count and count > 0 for count in counts)
    controls["all_controls_empty"] = all(count == 0 for count in counts)
    return controls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--timeframes", nargs="+", choices=TIMEFRAME_MINUTES, default=list(TIMEFRAME_MINUTES))
    parser.add_argument("--data-dir", type=Path, default=Path("data/historical"))
    parser.add_argument("--sessions-file", type=Path, default=Path("config/market_sessions_xauusd.json"))
    parser.add_argument("--terminal-path", default=r"C:\Program Files\MetaTrader 5\terminal64.exe")
    parser.add_argument("--timeout", type=int, default=60_000)
    args = parser.parse_args()

    with args.sessions_file.open(encoding="utf-8-sig") as schedule_file:
        schedule_data = json.load(schedule_file)
    local_timezone = ZoneInfo(schedule_data.get("timezone", "UTC"))
    store = ParquetCandleStore(args.data_dir)

    if not mt5.initialize(args.terminal_path, timeout=args.timeout):
        print(json.dumps({"connected": False, "error": str(mt5.last_error())}, indent=2))
        return 2

    try:
        terminal = mt5.terminal_info()
        if terminal is None or not terminal.connected:
            print(json.dumps({"connected": False, "error": str(mt5.last_error())}, indent=2))
            return 3
        if not mt5.symbol_select(args.symbol, True):
            print(json.dumps({"connected": True, "symbol": args.symbol, "error": str(mt5.last_error())}, indent=2))
            return 4

        output = {
            "connected": True,
            "symbol": args.symbol,
            "schedule_timezone": schedule_data.get("timezone", "UTC"),
            "timeframes": {},
            "read_only": True,
            "interpretation_note": (
                "tick_result describes records returned by MT5, not official market status. "
                "Zero ticks with non-empty adjacent controls means MT5 returned no ticks for that interval; "
                "it does not change the supplied weekly session schedule."
            ),
        }
        for timeframe in args.timeframes:
            frame = store.read(args.symbol, timeframe)
            quality = summarize_data_quality(frame, timeframe, session_schedule=schedule_data)
            open_segments = [
                segment
                for gap in quality["gaps"]
                for segment in gap["missing_intervals"]
                if segment["session_status"] == "scheduled_open"
            ]
            closed_segments = [
                segment
                for gap in quality["gaps"]
                for segment in gap["missing_intervals"]
                if segment["session_status"] == "scheduled_closed"
            ]
            runs = [_audit_run(args.symbol, segment) for segment in open_segments]
            first_open_gap = next(
                (gap for gap in quality["gaps"] if gap["missing_slots_during_open_sessions"]),
                None,
            )
            output["timeframes"][timeframe] = {
                "candle_count": quality["candle_count"],
                "missing_open_slots": quality["missing_slots_during_open_sessions"],
                "missing_closed_slots": quality["slots_during_closed_sessions"],
                "scheduled_closed_intervals": closed_segments,
                "open_gap_runs": runs,
                "tick_count_known": all(run["tick_count"] is not None for run in runs),
                "ticks_found_in_open_gaps": sum(run["tick_count"] or 0 for run in runs),
                "tick_history_control": (
                    _audit_boundary_controls(args.symbol, timeframe, first_open_gap, local_timezone)
                    if first_open_gap
                    else None
                ),
            }
        print(json.dumps(output, indent=2))
        return 0
    finally:
        mt5.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
