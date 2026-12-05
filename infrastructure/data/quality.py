"""Reusable quality summaries for stored OHLC candle datasets."""

from __future__ import annotations

from datetime import timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from infrastructure.data.validator import validate_candles


TIMEFRAME_MINUTES = {"M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}
WEEKDAYS = {name: index for index, name in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))}


def _prepare_schedule(schedule: dict | None):
    if schedule is None:
        return None
    if not isinstance(schedule, dict) or not isinstance(schedule.get("sessions"), list):
        raise ValueError("Session schedule must contain a 'sessions' list.")
    if not schedule["sessions"]:
        raise ValueError("Session schedule must contain at least one open session.")
    try:
        timezone = ZoneInfo(schedule.get("timezone", "UTC"))
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError("Session schedule timezone must be a valid IANA name.") from exc
    sessions = []
    for session in schedule["sessions"]:
        try:
            day = session["day"]
            weekday = WEEKDAYS[day[:3].title()]
            start = _minute_of_day(session["open"])
            end = _minute_of_day(session["close"])
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError("Each session needs day, open, and close fields (for example Mon, 01:00, 23:00).") from exc
        sessions.append((weekday, start, end))
    return timezone, sessions


def _minute_of_day(value: str) -> int:
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("Session times must use HH:MM.")
    hour, minute = (int(part) for part in parts)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError("Session times must use valid 24-hour clock values.")
    return hour * 60 + minute


def _is_scheduled_open(timestamp, schedule) -> bool:
    timezone, sessions = schedule
    local = timestamp.to_pydatetime().astimezone(timezone)
    minute = local.hour * 60 + local.minute
    for weekday, start, end in sessions:
        if start < end and local.weekday() == weekday and start <= minute < end:
            return True
        if start >= end:
            if local.weekday() == weekday and minute >= start:
                return True
            if local.weekday() == (weekday + 1) % 7 and minute < end:
                return True
    return False


def _missing_interval_segments(absent, schedule, interval) -> list[dict]:
    """Group absent candle slots into contiguous open/closed calendar spans."""
    if not len(absent):
        return []
    if schedule is None:
        return [{
            "from_utc": absent[0].isoformat(),
            "to_utc_exclusive": (absent[-1] + interval).isoformat(),
            "from_local": None,
            "to_local_exclusive": None,
            "missing_slots": len(absent),
            "session_status": "unclassified",
        }]

    timezone, _ = schedule
    segments = []
    start = previous = absent[0]
    is_open = _is_scheduled_open(start, schedule)

    def append_segment(segment_start, last_slot, scheduled_open):
        end = last_slot + interval
        segments.append({
            "from_utc": segment_start.isoformat(),
            "to_utc_exclusive": end.isoformat(),
            "from_local": segment_start.to_pydatetime().astimezone(timezone).isoformat(),
            "to_local_exclusive": end.to_pydatetime().astimezone(timezone).isoformat(),
            "missing_slots": int((last_slot - segment_start) / interval) + 1,
            "session_status": "scheduled_open" if scheduled_open else "scheduled_closed",
        })

    for timestamp in absent[1:]:
        slot_open = _is_scheduled_open(timestamp, schedule)
        if slot_open != is_open:
            append_segment(start, previous, is_open)
            start = timestamp
            is_open = slot_open
        previous = timestamp
    append_segment(start, previous, is_open)
    return segments


def summarize_data_quality(frame: pd.DataFrame, timeframe: str, session_schedule: dict | None = None) -> dict:
    """Summarize candle coverage and gaps without treating weekends as faults.

    The supplied weekly schedule divides each gap into closed-session slots
    and missing open-session slots. Each gap exposes contiguous missing
    intervals in UTC and the schedule's local timezone. No calendar is inferred
    when none is given.
    """
    if timeframe not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    deduplicated = frame
    if not isinstance(frame, pd.DataFrame) or "time" not in frame.columns:
        data = validate_candles(frame)  # raise the standard validation error
        duplicate_count = 0
        input_rows = len(data)
    else:
        input_rows = len(frame)
        times = pd.to_datetime(frame["time"], utc=True, errors="coerce")
        duplicate_count = int(times.duplicated().sum())
        deduplicated = frame.copy()
        deduplicated["time"] = times
        deduplicated = deduplicated.drop_duplicates(subset="time", keep="last")
    data = validate_candles(deduplicated)
    schedule = _prepare_schedule(session_schedule)
    interval = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    gaps = []
    for previous, current in zip(data.time.iloc[:-1], data.time.iloc[1:]):
        delta = current - previous
        if delta <= interval:
            continue
        absent = pd.date_range(previous + interval, current, freq=interval, inclusive="left")
        segments = _missing_interval_segments(absent, schedule, interval)
        if schedule is None:
            open_missing = closed_missing = None
            classification = "unclassified_gap"
        else:
            open_missing = sum(_is_scheduled_open(ts, schedule) for ts in absent)
            closed_missing = len(absent) - open_missing
            if open_missing == 0 and closed_missing > 0:
                classification = "likely_market_closure"
            elif open_missing > 0 and closed_missing > 0:
                classification = "mixed_closure_and_open_gap"
            else:
                classification = "unexplained"
        gaps.append({
            "from_utc": previous.isoformat(),
            "to_utc": current.isoformat(),
            "elapsed_seconds": int(delta.total_seconds()),
            "nominal_intervals_elapsed": round(delta / interval),
            "missing_slots_during_open_sessions": open_missing,
            "slots_during_closed_sessions": closed_missing,
            "classification": classification,
            "missing_intervals": segments,
        })
    closure_count = sum(gap["classification"] == "likely_market_closure" for gap in gaps)
    mixed_count = sum(gap["classification"] == "mixed_closure_and_open_gap" for gap in gaps)
    unexplained_count = sum(gap["classification"] == "unexplained" for gap in gaps)
    unclassified_count = sum(gap["classification"] == "unclassified_gap" for gap in gaps)
    open_missing_total = sum(gap["missing_slots_during_open_sessions"] or 0 for gap in gaps)
    closed_slots_total = sum(gap["slots_during_closed_sessions"] or 0 for gap in gaps)
    return {
        "timeframe": timeframe,
        "session_schedule_used": session_schedule is not None,
        "input_row_count": input_rows,
        "candle_count": len(data),
        "duplicate_timestamps": duplicate_count,
        "first_candle_utc": data.time.iloc[0].isoformat() if not data.empty else None,
        "last_candle_utc": data.time.iloc[-1].isoformat() if not data.empty else None,
        "gap_count": len(gaps),
        "likely_market_closure_gap_count": closure_count,
        "mixed_closure_and_open_gap_count": mixed_count,
        "unexplained_gap_count": unexplained_count,
        "unclassified_gap_count": unclassified_count,
        "missing_slots_during_open_sessions": open_missing_total if schedule is not None else None,
        "slots_during_closed_sessions": closed_slots_total if schedule is not None else None,
        "gaps": gaps,
    }
