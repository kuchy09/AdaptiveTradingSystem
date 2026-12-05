"""Read-only adapters for official U.S. economic release calendars."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timezone
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class CalendarFeedError(RuntimeError):
    pass


_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AdaptiveTradingSystem/1.0",
    "Accept": "text/calendar, application/json, text/html;q=0.9, */*;q=0.8",
}


def _get_text(url: str, *, timeout: float, limit: int = 4_000_000) -> str:
    request = Request(url, headers=_HEADERS)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(limit + 1)
    except HTTPError as exc:
        raise CalendarFeedError(f"Calendar request failed: HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise CalendarFeedError(f"Calendar request failed: {type(exc).__name__}") from exc
    if len(raw) > limit:
        raise CalendarFeedError("Calendar response exceeded the size limit")
    return raw.decode("utf-8-sig", errors="replace")


def _parse_ics_datetime(value: str, params: str = "") -> datetime | None:
    value = value.strip()
    if not value:
        return None
    if re.fullmatch(r"\d{8}", value):
        return datetime.combine(date(int(value[:4]), int(value[4:6]), int(value[6:8])), time.min, timezone.utc)
    if re.fullmatch(r"\d{8}T\d{6}Z", value):
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    if re.fullmatch(r"\d{8}T\d{6}", value):
        parsed = datetime.strptime(value, "%Y%m%dT%H%M%S")
        tz_match = re.search(r"TZID=([^;:]+)", params)
        tz_name = tz_match.group(1) if tz_match else "America/New_York"
        if tz_name in {"US-Eastern", "EST5EDT"}:
            tz_name = "America/New_York"
        try:
            return parsed.replace(tzinfo=ZoneInfo(tz_name)).astimezone(timezone.utc)
        except ZoneInfoNotFoundError:
            return None
    return None


def _parse_ics(text: str, *, provider: str) -> list[dict]:
    lines = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.startswith((" ", "\t")) and lines:
            lines[-1] += line[1:]
        else:
            lines.append(line)
    events = []
    current = None
    for line in lines:
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT" and current is not None:
            start = current.get("DTSTART")
            if start and current.get("SUMMARY"):
                title = current["SUMMARY"].replace(r"\,", ",").replace(r"\;", ";").replace(r"\n", " ")
                events.append({
                    "provider": provider,
                    "title": title[:300],
                    "scheduled_at_utc": start.isoformat(),
                    "url": current.get("URL"),
                    "uid": current.get("UID"),
                })
            current = None
        elif current is not None and ":" in line:
            left, value = line.split(":", 1)
            key, *params = left.split(";")
            key = key.upper()
            if key == "DTSTART":
                current[key] = _parse_ics_datetime(value, ";".join(params))
            elif key in {"SUMMARY", "URL", "UID"}:
                current[key] = value.strip()
    if not events:
        raise CalendarFeedError("Calendar contained no parseable events")
    return events


class _FOMCRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[str] = []
        self.in_row = False
        self.row_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        classes = attr.get("class", "").split()
        if tag == "div" and "fomc-meeting" in classes:
            if self.in_row:
                self.rows.append(" ".join(self.row_parts))
            self.in_row = True
            self.row_parts = []
        if self.in_row and tag == "a" and attr.get("id", "").isdigit():
            self.row_parts.append(f"YEAR:{attr['id']}")

    def handle_endtag(self, tag):
        if tag == "div" and self.in_row:
            # A nested div may close here; the row is finalized at the next row or EOF.
            pass

    def handle_data(self, data):
        if self.in_row and data.strip():
            self.row_parts.append(data.strip())


def _fomc_events(html: str) -> list[dict]:
    # The Fed meeting rows include the month and date range; no release hour is
    # inferred because this page does not promise an hour for the meeting itself.
    events = []
    year_headers = list(re.finditer(r'<h4>\s*<a[^>]*>\s*(20\d{2}) FOMC Meetings\s*</a>\s*</h4>', html))
    row_starts = [match.start() for match in re.finditer(r'<div class="[^"]*row fomc-meeting', html)]
    months = {name.casefold(): index for index, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"), 1
    )}
    for index, row_start in enumerate(row_starts):
        row_end = row_starts[index + 1] if index + 1 < len(row_starts) else len(html)
        row = html[row_start:row_end]
        applicable = [header for header in year_headers if header.start() < row_start]
        year = int(applicable[-1].group(1)) if applicable else datetime.now(timezone.utc).year
        month_match = re.search(r"<strong>\s*([A-Za-z]+)\s*</strong>", row)
        date_match = re.search(r"fomc-meeting__date[^>]*>\s*(\d{1,2})(?:\s*[-–]\s*(\d{1,2}))?", row)
        if not month_match or not date_match or month_match.group(1).casefold() not in months:
            continue
        month = months[month_match.group(1).casefold()]
        first_day = int(date_match.group(1))
        last_day = int(date_match.group(2) or date_match.group(1))
        first = date(int(year), month, first_day)
        end_month, end_year = month, int(year)
        if last_day < first_day:
            end_month += 1
            if end_month > 12:
                end_month, end_year = 1, end_year + 1
        last = date(end_year, end_month, last_day)
        events.append({
            "provider": "Federal Reserve",
            "title": "FOMC meeting",
            "start_date": first.isoformat(),
            "end_date": last.isoformat(),
            "scheduled_at_utc": None,
            "url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        })
    if not events:
        raise CalendarFeedError("Fed FOMC calendar contained no parseable meetings")
    return events


class OfficialEconomicCalendarSource:
    """Fetch BLS, BEA, and Federal Reserve schedules without credentials."""

    sources = {
        "BLS": "https://www.bls.gov/schedule/news_release/bls.ics",
        "BEA": "https://apps.bea.gov/API/signup/release_dates.json",
        "Federal_Reserve": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    }

    def __init__(self, *, timeout: float = 12):
        self.timeout = timeout

    def fetch(self, *, now: datetime | None = None, upcoming_days: int = 60) -> dict:
        if upcoming_days < 0:
            raise ValueError("upcoming_days must be non-negative")
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        now = now.astimezone(timezone.utc)
        providers = {}
        all_events = []
        for name, url in self.sources.items():
            try:
                payload = _get_text(url, timeout=self.timeout)
                if name == "BLS":
                    events = _parse_ics(payload, provider="BLS")
                elif name == "BEA":
                    data = json.loads(payload)
                    events = []
                    for title, value in data.items():
                        if not isinstance(value, dict) or not isinstance(value.get("release_dates"), list):
                            continue
                        for raw in value["release_dates"]:
                            try:
                                timestamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                                if timestamp.tzinfo is None:
                                    continue
                            except ValueError:
                                continue
                            events.append({"provider": "BEA", "title": str(title)[:300],
                                           "scheduled_at_utc": timestamp.astimezone(timezone.utc).isoformat(),
                                           "url": url})
                    if not events:
                        raise CalendarFeedError("BEA calendar contained no parseable release dates")
                else:
                    events = _fomc_events(payload)
                providers[name] = {"status": "connected", "event_count": len(events), "url": url}
                all_events.extend(events)
            except (CalendarFeedError, json.JSONDecodeError) as exc:
                providers[name] = {"status": "error", "error": str(exc), "url": url}
            except Exception as exc:
                providers[name] = {"status": "error", "error": type(exc).__name__, "url": url}
        all_events.sort(key=lambda row: (row.get("scheduled_at_utc") or row.get("start_date") or "", row["provider"], row["title"]))
        window_end = now.timestamp() + upcoming_days * 86400
        upcoming = []
        for row in all_events:
            raw = row.get("scheduled_at_utc") or row.get("start_date")
            try:
                stamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
            seconds = stamp.astimezone(timezone.utc).timestamp()
            if now.timestamp() <= seconds <= window_end:
                upcoming.append(row)
        return {"providers": providers, "events": upcoming, "upcoming_event_count": len(upcoming),
                "window_days": upcoming_days, "checked_at_utc": now.isoformat()}
