"""Small helpers shared by the agent modules."""

from core.contracts import AgentReport, utc_now


def make_report(agent_id, instrument, timeframe, signal, confidence, summary, evidence=(), invalidation=(), veto=False, timestamp=None):
    return AgentReport(
        agent_id=agent_id, instrument=instrument, timeframe=timeframe,
        timestamp=timestamp or utc_now(), signal=signal, confidence=float(confidence),
        summary=summary, evidence=tuple(evidence), invalidation=tuple(invalidation), veto=veto,
    )
