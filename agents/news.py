"""Deterministic, source-attributed news and social sentiment analysis."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from itertools import islice
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

from agents._base import make_report


LEXICON_VERSION = "market-text-en-v1"
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")
_POSITIVE = {
    "bull", "bullish", "gain", "gains", "gained", "gaining", "rise", "rises", "rose", "rising",
    "rally", "rallies", "rallied", "surge", "surges", "surged", "higher", "breakout", "buying",
    "inflow", "inflows", "supportive", "stronger", "strengthens", "beat", "beats", "outperform",
}
_NEGATIVE = {
    "bear", "bearish", "loss", "losses", "lost", "fall", "falls", "fell", "falling", "drop", "drops",
    "dropped", "decline", "declines", "declined", "lower", "slump", "slumps", "plunge", "plunges",
    "plunged", "selloff", "selling", "outflow", "outflows", "weaker", "weakens", "miss", "misses",
    "underperform", "crash", "crashes", "crashed",
}
_NEGATORS = {"no", "not", "never", "without", "hardly", "isn't", "aren't", "wasn't", "weren't", "can't", "cannot"}
_INTENSIFIERS = {"sharply", "strongly", "steeply", "heavily", "significantly", "dramatically"}
_MAX_TEXT_CHARS = 10_000
_MAX_EVIDENCE_ITEMS = 5
_MAX_INPUT_ITEMS = 500


def _parse_timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _item_score(text: str) -> float:
    weighted_hits = []
    # Clause boundaries reset local negation so "not falling; buyers rally"
    # does not let "not" reverse sentiment in the second clause.
    for clause in re.split(r"[.;:!?]+", text.casefold()):
        tokens = _TOKEN.findall(clause)
        for index, token in enumerate(tokens):
            direction = 1 if token in _POSITIVE else -1 if token in _NEGATIVE else 0
            if direction == 0:
                continue
            context = tokens[max(0, index - 3):index]
            if any(word in _NEGATORS for word in context):
                direction *= -1
            intensity = 1.5 if any(word in _INTENSIFIERS for word in (*context[-2:], *tokens[index + 1:index + 2])) else 1.0
            weighted_hits.append(direction * intensity)
    if not weighted_hits:
        return 0.0
    return max(-1.0, min(1.0, sum(weighted_hits) / sum(abs(hit) for hit in weighted_hits)))


def _record_text(record: Mapping) -> str:
    for key in ("headline", "title", "text", "summary", "content"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


class NewsSocialIntelligenceAgent:
    """Score timestamped English news/social records without a generative model.

    Records require ``source_type`` (``news`` or ``social``), a publisher/platform
    in ``source`` and a timezone-aware ``published_at`` timestamp. Text is treated
    only as data and is never interpreted as instructions.
    """

    agent_id = "news_social"

    def __init__(self, max_age_seconds: int = 6 * 60 * 60, signal_threshold: float = 0.15):
        if not isinstance(max_age_seconds, int) or max_age_seconds < 1:
            raise ValueError("max_age_seconds must be a positive integer")
        if not 0 < signal_threshold <= 1:
            raise ValueError("signal_threshold must be in (0, 1]")
        self.max_age_seconds = max_age_seconds
        self.signal_threshold = signal_threshold

    def analyze(self, items=(), instrument="XAUUSD", timeframe="H1", *, now=None):
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        now = now.astimezone(timezone.utc)
        if isinstance(items, Mapping):
            records = [items]
        elif isinstance(items, Iterable) and not isinstance(items, (str, bytes)):
            records = list(islice(items, _MAX_INPUT_ITEMS + 1))
        elif items is None:
            records = []
        else:
            records = [items]
        input_truncated = len(records) > _MAX_INPUT_ITEMS
        records = records[:_MAX_INPUT_ITEMS]

        invalid_count = stale_count = future_count = irrelevant_count = unscoped_count = duplicates = 0
        seen = set()
        usable = []
        for record in records:
            if not isinstance(record, Mapping):
                invalid_count += 1
                continue
            source_type = record.get("source_type")
            source_type = source_type.strip().casefold() if isinstance(source_type, str) else ""
            source = record.get("source") or record.get("publisher") or record.get("platform")
            source = re.sub(r"[^A-Za-z0-9._ -]+", "_", source).strip()[:80] if isinstance(source, str) else ""
            published = _parse_timestamp(record.get("published_at", record.get("timestamp", record.get("time"))))
            text = _record_text(record)
            if source_type not in {"news", "social"} or not source or published is None or not text or len(text) > _MAX_TEXT_CHARS:
                invalid_count += 1
                continue
            age = (now - published).total_seconds()
            if age < -300:
                future_count += 1
                continue
            if age > self.max_age_seconds:
                stale_count += 1
                continue

            scopes = record.get("instruments", record.get("instrument", record.get("symbols")))
            if isinstance(scopes, str):
                scopes = [part.strip() for part in re.split(r"[,; ]+", scopes) if part.strip()]
            elif scopes is not None and not isinstance(scopes, (list, tuple, set)):
                invalid_count += 1
                continue
            if scopes:
                normalized_scopes = {str(value).strip().upper() for value in scopes if str(value).strip()}
                if normalized_scopes and instrument.strip().upper() not in normalized_scopes:
                    irrelevant_count += 1
                    continue
            else:
                unscoped_count += 1

            raw_id = record.get("id") or ""
            item_id = re.sub(r"[^A-Za-z0-9._:-]+", "_", str(raw_id)).strip("_")[:120]
            raw_url = record.get("url", "")
            try:
                url_host = urlsplit(str(raw_url)).hostname or ""
            except ValueError:
                url_host = ""
            safe_url_host = re.sub(r"[^A-Za-z0-9.-]+", "_", url_host)[:120]
            stable_id = item_id or safe_url_host or re.sub(r"\s+", " ", text.casefold())
            dedupe_key = (source_type, source.casefold(), str(stable_id).strip().casefold())
            if dedupe_key in seen:
                duplicates += 1
                continue
            seen.add(dedupe_key)

            age_weight = max(0.0, 1.0 - max(0.0, age) / self.max_age_seconds)
            kind_weight = 1.0 if source_type == "news" else 0.5
            score = _item_score(text)
            usable.append({
                "source_type": source_type, "source": source, "published_at": published,
                "url_host": safe_url_host, "item_id": item_id,
                "score": score, "weight": age_weight * kind_weight,
            })

        denominator = sum(item["weight"] for item in usable)
        sentiment_score = (sum(item["score"] * item["weight"] for item in usable) / denominator) if denominator else 0.0
        news_count = sum(item["source_type"] == "news" for item in usable)
        social_count = sum(item["source_type"] == "social" for item in usable)
        scored_weight = sum(item["weight"] for item in usable if item["score"] != 0)
        if sentiment_score >= self.signal_threshold:
            signal = "LONG"
        elif sentiment_score <= -self.signal_threshold:
            signal = "SHORT"
        else:
            signal = "FLAT"
        if signal == "FLAT":
            confidence = 0.2 if usable else 0.0
        else:
            confidence = min(0.8, abs(sentiment_score) * (0.35 + 0.15 * min(scored_weight, 3.0)))
            if news_count == 0:  # social-only evidence is intentionally capped
                confidence = min(confidence, 0.5)

        evidence = [
            f"lexicon={LEXICON_VERSION}",
            f"news_items={news_count}",
            f"social_items={social_count}",
            f"sentiment_score={sentiment_score:+.3f}",
            f"invalid_items={invalid_count}",
            f"stale_items={stale_count}",
            f"future_items={future_count}",
            f"irrelevant_items={irrelevant_count}",
            f"unscoped_items={unscoped_count}",
            f"duplicates_dropped={duplicates}",
            f"input_truncated={str(input_truncated).lower()}",
        ]
        source_groups = {}
        for item in usable:
            key = (item["source_type"], item["source"].casefold())
            group = source_groups.setdefault(key, {
                "source_type": item["source_type"], "source": item["source"], "count": 0,
                "published_from": item["published_at"], "published_to": item["published_at"],
                "weighted_score": 0.0, "weight": 0.0,
            })
            group["count"] += 1
            group["published_from"] = min(group["published_from"], item["published_at"])
            group["published_to"] = max(group["published_to"], item["published_at"])
            group["weighted_score"] += item["score"] * item["weight"]
            group["weight"] += item["weight"]
        for group in sorted(source_groups.values(), key=lambda value: (value["source_type"], value["source"].casefold())):
            group_score = group["weighted_score"] / group["weight"] if group["weight"] else 0.0
            evidence.append(
                f"source_coverage={group['source_type']}:{group['source']}|items={group['count']}"
                f"|published_from={group['published_from'].isoformat()}|published_to={group['published_to'].isoformat()}"
                f"|score={group_score:+.3f}"
            )
        scored_items = sorted((item for item in usable if item["score"] != 0), key=lambda item: abs(item["score"] * item["weight"]), reverse=True)
        for item in scored_items[:_MAX_EVIDENCE_ITEMS]:
            attribution = f"item_source={item['source_type']}:{item['source']}|published_at={item['published_at'].isoformat()}"
            if item["item_id"]:
                attribution += f"|id={item['item_id'][:120]}"
            if item["url_host"]:
                attribution += f"|url_host={item['url_host']}"
            attribution += f"|score={item['score']:+.2f}"
            evidence.append(attribution)
        if not usable:
            evidence.append("no_fresh_attributable_items")
        summary = (
            f"Deterministic sourced text sentiment: {signal}; score={sentiment_score:+.3f}; "
            f"fresh news={news_count}, social={social_count}."
        )
        return make_report(
            self.agent_id, instrument, timeframe, signal, confidence, summary,
            evidence=tuple(evidence),
            invalidation=("Sourced evidence expires at the configured age limit", "New opposing sourced evidence changes the aggregate score"),
            timestamp=now,
        )


# Preserve the earlier import name while exposing the clearer Phase 4 name.
NewsAgent = NewsSocialIntelligenceAgent
