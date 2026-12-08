"""Small, bounded adapters for timestamped market news and social posts.

Credentials are read from environment variables and never logged or persisted.
The adapters normalize records to the NewsSocialIntelligenceAgent contract.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class FeedError(RuntimeError):
    pass


def _xml_local_name(tag):
    return tag.rsplit("}", 1)[-1].casefold()


def _xml_child_text(element, names):
    wanted = set(names)
    for child in element:
        if _xml_local_name(child.tag) in wanted:
            value = " ".join(part.strip() for part in child.itertext() if part.strip())
            if value:
                return value
    return ""


def _clean_feed_text(value):
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]*>", " ", value or ""))).strip()


def _feed_time(value):
    if not value:
        return None
    try:
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            parsed = parsedate_to_datetime(value.strip())
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


class RSSNewsSource:
    """Fetch public RSS/Atom headlines listed in the project feed config."""

    max_response_bytes = 2_000_000

    def __init__(self, *, config_path=None, timeout=10, limit_per_feed=50):
        self.config_path = Path(config_path) if config_path else (
            Path(__file__).resolve().parents[2] / "config" / "news_rss_feeds.json"
        )
        self.timeout = timeout
        self.limit_per_feed = min(max(int(limit_per_feed), 1), 100)
        self.feeds = []
        self.relevance_terms = []
        self.configuration_error = None
        self.last_errors = []
        try:
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.feeds = [
                item for item in config.get("feeds", [])
                if isinstance(item, dict) and isinstance(item.get("name"), str)
                and isinstance(item.get("url"), str) and item["url"].startswith("https://")
            ]
            self.relevance_terms = [
                item.casefold() for item in config.get("relevance_terms", [])
                if isinstance(item, str) and item.strip()
            ]
        except (OSError, ValueError, AttributeError) as exc:
            self.configuration_error = type(exc).__name__

    @property
    def configured(self):
        return bool(self.feeds)

    def _fetch_feed(self, feed, instrument):
        request = Request(feed["url"], headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AdaptiveTradingSystem/1.0",
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml",
        })
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            raise FeedError(f"RSS request failed: HTTP {exc.code}") from exc
        except (URLError, TimeoutError) as exc:
            raise FeedError(f"RSS request failed: {type(exc).__name__}") from exc
        if len(raw) > self.max_response_bytes:
            raise FeedError("RSS response exceeded the configured size limit")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise FeedError("RSS response was not valid XML") from exc

        records = []
        entries = [node for node in root.iter() if _xml_local_name(node.tag) in {"item", "entry"}]
        for entry in entries[:self.limit_per_feed]:
            title = _xml_child_text(entry, {"title"})
            summary = _xml_child_text(entry, {"description", "summary", "content", "encoded"})
            title = _clean_feed_text(title)[:10000]
            summary = _clean_feed_text(summary)[:10000]
            if not title:
                continue
            if self.relevance_terms and not any(
                term in f"{title} {summary}".casefold() for term in self.relevance_terms
            ):
                continue

            link = ""
            for child in entry:
                if _xml_local_name(child.tag) == "link":
                    link = child.attrib.get("href") or (child.text or "").strip()
                    if child.attrib.get("rel", "alternate") == "alternate" and link:
                        break
            published_raw = _xml_child_text(entry, {"pubdate", "published", "updated", "date"})
            published = _feed_time(published_raw)
            if published is None:
                continue
            source = str(feed["name"])[:80]
            records.append({
                "source_type": "news",
                "source": source,
                "published_at": published.isoformat(),
                "headline": title,
                "text": summary or title,
                "instrument": instrument,
                "id": link or f"{source}:{title.casefold()}",
                "url": link,
            })
        return records

    def fetch(self, instrument="XAUUSD"):
        if not self.feeds:
            detail = f" ({self.configuration_error})" if self.configuration_error else ""
            raise FeedError(f"No valid public RSS feeds are configured{detail}")
        records, failures, successful = [], [], 0
        for feed in self.feeds:
            try:
                records.extend(self._fetch_feed(feed, instrument))
                successful += 1
            except FeedError as exc:
                failures.append(f"{feed['name']}: {exc}")
        self.last_errors = failures
        if not successful:
            raise FeedError("All configured RSS feeds failed: " + "; ".join(failures))
        return records


class GDELTNewsSource:
    """Recent XAUUSD-relevant headlines from the public, no-key GDELT DOC API."""

    endpoint = "https://api.gdeltproject.org/api/v2/doc/doc"
    default_query = '(gold OR bullion OR XAUUSD OR "Federal Reserve")'

    def __init__(self, *, timeout=20, limit=25, query=None, timespan="6h",
                 cache_path=None, state_path=None):
        self.timeout = timeout
        self.limit = min(max(int(limit), 1), 250)
        self.query = query or self.default_query
        self.timespan = timespan
        data_dir = Path(__file__).resolve().parents[2] / "data" / "feeds"
        self.cache_path = Path(cache_path) if cache_path else data_dir / "gdelt_latest.json"
        self.state_path = Path(state_path) if state_path else data_dir / "gdelt_request_state.sqlite3"
        self.cache_max_age_seconds = 6 * 60 * 60
        self.last_errors = []

    def _cached_records(self, *, now=None):
        now = now or datetime.now(timezone.utc)
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
            retrieved = datetime.fromisoformat(str(payload["retrieved_at_utc"]).replace("Z", "+00:00"))
            if retrieved.tzinfo is None:
                return None
            age = (now - retrieved.astimezone(timezone.utc)).total_seconds()
            records = payload.get("records")
            if 0 <= age <= self.cache_max_age_seconds and isinstance(records, list):
                return records
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None

    def _reserve_request_slot(self):
        """Coordinate the public API's rate limit across processes on this machine."""
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.state_path, timeout=30) as db:
            db.execute("PRAGMA busy_timeout=30000")
            db.execute("""CREATE TABLE IF NOT EXISTS gdelt_request_state (
                id INTEGER PRIMARY KEY CHECK(id=1), last_requested REAL NOT NULL,
                cooldown_until REAL NOT NULL DEFAULT 0)""")
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT last_requested,cooldown_until FROM gdelt_request_state WHERE id=1").fetchone()
            now = time.time()
            if row and row[1] > now:
                db.commit()
                return False
            if row:
                delay = max(0.0, 5.2 - (now - row[0]))
                if delay:
                    time.sleep(delay)
                db.execute("UPDATE gdelt_request_state SET last_requested=?,cooldown_until=0 WHERE id=1",
                           (time.time(),))
            else:
                db.execute("INSERT INTO gdelt_request_state(id,last_requested,cooldown_until) VALUES(1,?,0)",
                           (now,))
            db.commit()
        return True

    def _cool_down(self, seconds=30):
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.state_path, timeout=30) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS gdelt_request_state (
                id INTEGER PRIMARY KEY CHECK(id=1), last_requested REAL NOT NULL,
                cooldown_until REAL NOT NULL DEFAULT 0)""")
            db.execute("INSERT INTO gdelt_request_state(id,last_requested,cooldown_until) VALUES(1,?,?) "
                       "ON CONFLICT(id) DO UPDATE SET cooldown_until=excluded.cooldown_until",
                       (time.time(), time.time() + seconds))

    def _save_cache(self, records):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        payload = {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "records": records}
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.cache_path)

    def fetch(self, instrument="XAUUSD"):
        # GDELT asks clients to keep DOC API traffic below one request per
        # five seconds. SQLite extends that limit across separately started runs.
        try:
            reserved = self._reserve_request_slot()
        except (OSError, sqlite3.Error) as exc:
            self.last_errors = [f"GDELT rate-limit state unavailable: {type(exc).__name__}"]
            cached = self._cached_records()
            if cached is not None:
                return cached
            raise FeedError(self.last_errors[0]) from exc
        if not reserved:
            self.last_errors = ["GDELT cooldown active after a recent provider error"]
            cached = self._cached_records()
            if cached is not None:
                return cached
            raise FeedError(self.last_errors[0])
        params = urlencode({
            "query": self.query,
            "mode": "artlist",
            "format": "json",
            "maxrecords": self.limit,
            "sort": "datedesc",
            "timespan": self.timespan,
        })
        try:
            payload = _get_json(
                f"{self.endpoint}?{params}", timeout=self.timeout,
            )
        except FeedError as exc:
            try:
                self._cool_down()
            except (OSError, sqlite3.Error) as state_exc:
                self.last_errors = [
                    f"{exc}; cooldown state unavailable: {type(state_exc).__name__}"
                ]
            else:
                self.last_errors = [str(exc)]
            cached = self._cached_records()
            if cached is not None:
                return cached
            raise
        articles = payload.get("articles", []) if isinstance(payload, dict) else None
        if not isinstance(articles, list):
            raise FeedError("GDELT returned an unexpected article-list response")

        records = []
        for item in articles:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = item.get("url")
            published = item.get("seendate") or item.get("publishedDate")
            if not isinstance(title, str) or not title.strip() or not isinstance(published, str):
                continue
            try:
                if len(published) == 16 and published.endswith("Z"):
                    parsed = datetime.strptime(published, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                elif len(published) == 14 and published.endswith("Z"):
                    parsed = datetime.strptime(published, "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
                else:
                    parsed = datetime.fromisoformat(published.replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            records.append({
                "source_type": "news",
                "source": str(item.get("domain") or "GDELT"),
                "published_at": parsed.astimezone(timezone.utc).isoformat(),
                "headline": title.strip()[:10000],
                "text": title.strip()[:10000],
                "instrument": instrument,
                "id": str(url or ""),
                "url": str(url or ""),
            })
        self.last_errors = []
        try:
            self._save_cache(records)
        except OSError as exc:
            self.last_errors = [f"GDELT cache unavailable: {type(exc).__name__}"]
        return records


def _credential(name):
    """Read process env first, then a git-ignored project .env without logging it."""
    value = os.getenv(name)
    if value:
        return value
    env_path = Path(__file__).resolve().parents[2] / ".env"
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, separator, raw = line.partition("=")
            if separator and key.strip() == name:
                value = raw.strip().strip('"').strip("'")
                if value:
                    os.environ[name] = value
                    return value
    except OSError:
        pass
    return None


def _get_json(url, *, headers=None, timeout=8, retry_429_after_seconds=0):
    request = Request(url, headers={"User-Agent": "AdaptiveTradingSystem/1.0", **(headers or {})})
    attempt = 0
    while True:
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read(2_000_001))
            break
        except HTTPError as exc:
            if exc.code == 429 and attempt == 0 and retry_429_after_seconds > 0:
                attempt += 1
                exc.close()
                time.sleep(retry_429_after_seconds)
                continue
            raise FeedError(f"Feed request failed: HTTP {exc.code}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            reason = getattr(exc, "reason", None)
            detail = type(reason).__name__ if reason is not None else type(exc).__name__
            raise FeedError(f"Feed request failed: {detail}") from exc
    if not isinstance(payload, (dict, list)):
        raise FeedError("Feed returned an unexpected payload")
    return payload


class FMPNewsSource:
    """Recent financial news; requires FMP_API_KEY and provider access."""
    endpoint = "https://financialmodelingprep.com/stable/news/general-latest"

    def __init__(self, api_key=None, *, timeout=8, limit=100):
        self.api_key = api_key or _credential("FMP_API_KEY")
        self.timeout, self.limit = timeout, min(max(int(limit), 1), 250)

    def fetch(self, instrument="XAUUSD"):
        if not self.api_key:
            raise FeedError("FMP_API_KEY is not configured")
        query = urlencode({"page": 0, "limit": self.limit, "apikey": self.api_key})
        payload = _get_json(f"{self.endpoint}?{query}", timeout=self.timeout)
        if not isinstance(payload, list):
            raise FeedError("FMP news response must be a list")
        records = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            title, text = item.get("title", ""), item.get("text", "")
            combined = f"{title} {text}".casefold()
            if instrument.upper() == "XAUUSD" and not any(term in combined for term in
                    ("gold", "bullion", "precious metal", "federal reserve", "interest rate", "inflation", "dollar")):
                continue
            published = item.get("publishedDate") or item.get("date")
            if isinstance(published, str):
                try:
                    parsed = datetime.fromisoformat(published.replace("Z", "+00:00"))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    published = parsed.astimezone(timezone.utc).isoformat()
                except ValueError:
                    continue
            source = item.get("publisher") or item.get("site") or "FMP"
            if title and published:
                records.append({"source_type": "news", "source": str(source),
                                "published_at": str(published),
                                "headline": str(title)[:10000], "text": str(text)[:10000],
                                "instrument": instrument, "id": item.get("url") or item.get("link") or ""})
        return records


class XRecentSearchSource:
    """X recent posts; requires an X developer Bearer token with search access."""
    endpoint = "https://api.x.com/2/tweets/search/recent"

    def __init__(self, bearer_token=None, *, timeout=8, limit=100, query=None):
        self.bearer_token = bearer_token or _credential("X_BEARER_TOKEN")
        self.timeout, self.limit = timeout, min(max(int(limit), 10), 100)
        self.query = query or '(gold OR XAUUSD OR bullion OR "Federal Reserve") lang:en -is:retweet'

    def fetch(self, instrument="XAUUSD"):
        if not self.bearer_token:
            raise FeedError("X_BEARER_TOKEN is not configured")
        params = urlencode({"query": self.query, "max_results": self.limit,
                            "tweet.fields": "created_at,author_id,lang,public_metrics"})
        payload = _get_json(f"{self.endpoint}?{params}",
                            headers={"Authorization": f"Bearer {self.bearer_token}"}, timeout=self.timeout)
        records = []
        for item in payload.get("data", []) if isinstance(payload, dict) else []:
            if not isinstance(item, dict) or not item.get("text") or not item.get("created_at"):
                continue
            records.append({"source_type": "social", "source": "X", "published_at": item["created_at"],
                            "text": str(item["text"])[:10000], "instrument": instrument,
                            "id": str(item.get("id", ""))})
        return records


class CombinedNewsSocialSource:
    def __init__(self, *sources):
        self.sources = tuple(sources)

    def fetch(self, instrument="XAUUSD"):
        rows = []
        errors = []
        for source in self.sources:
            try:
                rows.extend(source.fetch(instrument))
            except FeedError as exc:
                errors.append(str(exc))
        if errors:
            raise FeedError("Required news/social source is unavailable: " + "; ".join(errors))
        return rows


class MultiSourceNewsSocialSource:
    """Use records from available sources; fail only when every source fails."""

    def __init__(self, *sources):
        self.sources = tuple(sources)
        self.last_errors = []

    def fetch(self, instrument="XAUUSD"):
        records, errors, successful = [], [], 0
        for source in self.sources:
            try:
                records.extend(source.fetch(instrument))
                successful += 1
                errors.extend(getattr(source, "last_errors", ()))
            except FeedError as exc:
                errors.append(str(exc))
        self.last_errors = errors
        if not successful:
            raise FeedError("All configured news/social sources failed: " + "; ".join(errors))

        deduplicated, seen = [], set()
        for record in records:
            key = (record.get("url") or record.get("id") or record.get("headline") or "").strip().casefold()
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            deduplicated.append(record)
        return deduplicated
