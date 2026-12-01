"""Small, bounded adapters for timestamped market news and social posts.

Credentials are read from environment variables and never logged or persisted.
The adapters normalize records to the NewsSocialIntelligenceAgent contract.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class FeedError(RuntimeError):
    pass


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


def _get_json(url, *, headers=None, timeout=8):
    request = Request(url, headers={"User-Agent": "AdaptiveTradingSystem/1.0", **(headers or {})})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read(2_000_001))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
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
