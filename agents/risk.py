"""Independent hard-veto checks for decision proposals."""

from __future__ import annotations

from agents._base import make_report


class RiskAgent:
    agent_id = "risk"

    def review(
        self, reports, *, instrument="XAUUSD", timeframe="H1", equity=None,
        peak_equity=None, spread=None, atr=None, max_drawdown_fraction=0.1,
        max_spread_to_atr=0.2,
    ):
        reasons = []
        if equity is None or peak_equity is None or equity <= 0 or peak_equity <= 0:
            reasons.append("invalid_equity_snapshot")
        elif (peak_equity - equity) / peak_equity >= max_drawdown_fraction:
            reasons.append("drawdown_limit")
        if spread is None or atr is None or atr <= 0 or spread < 0:
            reasons.append("invalid_spread_or_volatility")
        elif spread / atr > max_spread_to_atr:
            reasons.append("spread_too_wide")
        if any(not report.is_fresh() for report in reports):
            reasons.append("stale_agent_report")
        if any(report.veto for report in reports):
            reasons.append("upstream_risk_veto")
        veto = bool(reasons)
        return make_report(
            self.agent_id, instrument, timeframe, "FLAT", 1.0 if veto else 0.8,
            "Risk veto: " + ", ".join(reasons) if veto else "Risk checks passed; this report does not authorize a trade.",
            evidence=tuple(reasons) if veto else ("drawdown_within_limit", "spread_within_limit"), veto=veto,
        )
