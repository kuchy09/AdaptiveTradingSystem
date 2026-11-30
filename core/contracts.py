"""Versioned, validated contracts shared by independent analysis agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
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
        if not self.agent_id.strip() or not self.instrument.strip() or not self.timeframe.strip():
            raise ValueError("agent_id, instrument and timeframe are required")
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        if self.signal not in SIGNALS:
            raise ValueError(f"signal must be one of {sorted(SIGNALS)}")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.schema_version != 1:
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

    def __post_init__(self):
        if self.action not in DECISIONS:
            raise ValueError(f"action must be one of {sorted(DECISIONS)}")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.timestamp.tzinfo is None:
            raise ValueError("timestamp must include a timezone")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["timestamp"] = self.timestamp.astimezone(timezone.utc).isoformat()
        value["contributing_agents"] = list(self.contributing_agents)
        return value
