"""Small, bounded adapters for timestamped market news and social posts.

Credentials are read from environment variables and never logged or persisted.
The adapters normalize records to the NewsSocialIntelligenceAgent contract.
"""

from __future__ import annotations

import json
import os
import re
import threading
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
    _request_lock = threading.Lock()
    _last_request_at = 0.0

    def __init__(self, *, timeout=20, limit=25, query=None, timespan="6h"):
        self.timeout = timeout
        self.limit = min(max(int(limit), 1), 250)
        self.query = query or self.default_query
        self.timespan = timespan

    def fetch(self, instrument="XAUUSD"):
        # GDELT asks clients to keep DOC API traffic below one request per
        # five seconds. Serialize calls made by this process and leave margin.
        with self._request_lock:
            elapsed = time.monotonic() - type(self)._last_request_at
            if elapsed < 5.1:
                time.sleep(5.1 - elapsed)
            type(self)._last_request_at = time.monotonic()
        params = urlencode({
            "query": self.query,
            "mode": "artlist",
            "format": "json",
            "maxrecords": self.limit,
            "sort": "datedesc",
            "timespan": self.timespan,
        })
        payload = _get_json(
            f"{self.endpoint}?{params}", timeout=self.timeout,
            retry_429_after_seconds=5.1,
        )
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
            raise FeedError(f"Feed request failed: {type(exc).__name__}") from exc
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
