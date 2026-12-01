"""Versioned, validated contracts shared by independent analysis agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any


SIGNALS = {"LONG", "SHORT", "FLAT"}
DECISIONS = {"LONG", "SHORT", "NO_TRADE"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class AgentReport:
    agent_id: str
    instrument: str
    timeframe: str
    timestamp: datetime
    signal: str
    confidence: float
    summary: str
    evidence: tuple[str, ...] = field(default_factory=tuple)
    invalidation: tuple[str, ...] = field(default_factory=tuple)
    veto: bool = False
    schema_version: int = 1

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.agent_id, self.instrument, self.timeframe, self.summary)):
            raise ValueError("agent_id, instrument and timeframe are required")
        if not isinstance(self.timestamp, datetime) or self.timestamp.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        if not isinstance(self.signal, str) or self.signal not in SIGNALS:
            raise ValueError(f"signal must be one of {sorted(SIGNALS)}")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(self.veto, bool):
            raise ValueError("veto must be boolean")
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ValueError("unsupported AgentReport schema version")

    def is_fresh(self, now: datetime | None = None, max_age_seconds: int = 600) -> bool:
        now = now or utc_now()
        age = (now.astimezone(timezone.utc) - self.timestamp.astimezone(timezone.utc)).total_seconds()
        return 0 <= age <= max_age_seconds

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["timestamp"] = self.timestamp.astimezone(timezone.utc).isoformat()
        value["evidence"] = list(self.evidence)
        value["invalidation"] = list(self.invalidation)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "AgentReport":
        """Parse and validate a serialized agent report at the executive boundary."""
        if not isinstance(value, dict):
            raise ValueError("Agent report must be a JSON object")
        required = {"agent_id", "instrument", "timeframe", "timestamp", "signal", "confidence", "summary"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"Agent report is missing fields: {', '.join(sorted(missing))}")
        timestamp = value["timestamp"]
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError("Agent report timestamp is invalid") from exc
        evidence = value.get("evidence", ())
        invalidation = value.get("invalidation", ())
        if (not isinstance(evidence, (list, tuple)) or not all(isinstance(item, str) for item in evidence)
                or not isinstance(invalidation, (list, tuple)) or not all(isinstance(item, str) for item in invalidation)):
            raise ValueError("Agent report evidence and invalidation must be string lists")
        if not isinstance(value.get("veto", False), bool):
            raise ValueError("Agent report veto must be boolean")
        return cls(
            agent_id=value["agent_id"], instrument=value["instrument"],
            timeframe=value["timeframe"], timestamp=timestamp, signal=value["signal"],
            confidence=value["confidence"], summary=value["summary"],
            evidence=tuple(evidence), invalidation=tuple(invalidation),
            veto=value.get("veto", False), schema_version=value.get("schema_version", 1),
        )


@dataclass(frozen=True)
class Decision:
    instrument: str
    timestamp: datetime
    action: str
    confidence: float
    rationale: str
    contributing_agents: tuple[str, ...] = field(default_factory=tuple)
    risk_vetoed: bool = False
    explanation: str | None = None
    schema_version: int = 1
    timeframe: str | None = None

    def __post_init__(self):
        if not isinstance(self.instrument, str) or not self.instrument.strip():
            raise ValueError("instrument is required")
        if not isinstance(self.action, str) or self.action not in DECISIONS:
            raise ValueError(f"action must be one of {sorted(DECISIONS)}")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(self.timestamp, datetime) or self.timestamp.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        if not isinstance(self.risk_vetoed, bool):
            raise ValueError("risk_vetoed must be boolean")
        if self.timeframe is not None and (not isinstance(self.timeframe, str) or not self.timeframe.strip()):
            raise ValueError("timeframe must be non-empty when supplied")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["timestamp"] = self.timestamp.astimezone(timezone.utc).isoformat()
        value["contributing_agents"] = list(self.contributing_agents)
        return value
