"""Fail-closed portfolio and trade-context risk review; never places orders."""

from __future__ import annotations

import math
from datetime import datetime

from agents._base import make_report
from core.contracts import AgentReport, utc_now
from infrastructure.execution.safety import validate_stop


class RiskAgent:
    agent_id = "risk"

    def review(
        self,
        reports=(),
        *,
        instrument="XAUUSD",
        timeframe="H1",
        equity=None,
        peak_equity=None,
        spread=None,
        atr=None,
        max_drawdown_fraction=0.10,
        max_spread_to_atr=0.20,
        daily_start_equity=None,
        max_daily_loss_fraction=0.03,
        planned_risk_fraction=None,
        max_trade_risk_fraction=0.01,
        open_risk_fraction=None,
        max_total_risk_fraction=0.03,
        free_margin=None,
        margin_level=None,
        min_margin_level=300.0,
        proposed_side=None,
        entry=None,
        stop=None,
        account_snapshot_time: datetime | None = None,
        market_snapshot_time: datetime | None = None,
        max_snapshot_age_seconds=30,
        now: datetime | None = None,
        max_report_age_seconds=600,
    ):
        """Review live account/trade snapshots and fresh agent reports.

        Required checks fail closed. Optional limits are checked when their
        corresponding account or proposed-trade inputs are supplied.
        Fractions are equity fractions, e.g. 0.01 means 1%.
        """
        reasons: list[str] = []
        evidence: list[str] = []
        if now is None:
            now = utc_now()
        elif not isinstance(now, datetime) or now.tzinfo is None:
            reasons.append("invalid_risk_review_timestamp")
            now = utc_now()

        thresholds = {
            "max_drawdown_fraction": (max_drawdown_fraction, 0.0, 1.0),
            "max_spread_to_atr": (max_spread_to_atr, 0.0, math.inf),
            "max_daily_loss_fraction": (max_daily_loss_fraction, 0.0, 1.0),
            "max_trade_risk_fraction": (max_trade_risk_fraction, 0.0, 0.02),
            "max_total_risk_fraction": (max_total_risk_fraction, 0.0, 1.0),
            "min_margin_level": (min_margin_level, 0.0, math.inf),
        }
        for name, (value, lower, upper) in thresholds.items():
            if not self._finite(value) or not lower < float(value) <= upper:
                reasons.append(f"invalid_limit:{name}")
                evidence.append(f"{name}=invalid")
            else:
                evidence.append(f"{name}={float(value):.6f}")

        has_trade_context = any(value is not None for value in (
            planned_risk_fraction, proposed_side, entry, stop,
        ))
        evidence.append(f"trade_context={'provided' if has_trade_context else 'not_provided'}")
        self._review_snapshot_times(
            reasons, evidence, account_snapshot_time, market_snapshot_time,
            max_snapshot_age_seconds, now, required=has_trade_context,
        )

        if not self._finite(equity) or float(equity) <= 0 or not self._finite(peak_equity) or float(peak_equity) <= 0:
            reasons.append("invalid_equity_snapshot")
        else:
            drawdown = max(0.0, (float(peak_equity) - float(equity)) / float(peak_equity))
            evidence.append(f"drawdown_fraction={drawdown:.6f}")
            if self._finite(max_drawdown_fraction) and drawdown >= float(max_drawdown_fraction):
                reasons.append("drawdown_limit")

        if not self._finite(spread) or float(spread) < 0 or not self._finite(atr) or float(atr) <= 0:
            reasons.append("invalid_spread_or_volatility")
        else:
            spread_ratio = float(spread) / float(atr)
            evidence.append(f"spread_to_atr={spread_ratio:.6f}")
            if self._finite(max_spread_to_atr) and spread_ratio > float(max_spread_to_atr):
                reasons.append("spread_too_wide")

        self._review_daily_loss(
            reasons, evidence, equity, daily_start_equity, max_daily_loss_fraction,
            required=has_trade_context,
        )
        self._review_exposure(
            reasons, evidence, planned_risk_fraction, max_trade_risk_fraction,
            open_risk_fraction, max_total_risk_fraction, required=has_trade_context,
        )
        self._review_margin(
            reasons, evidence, free_margin, margin_level, min_margin_level,
            required=has_trade_context,
        )
        self._review_stop(reasons, evidence, proposed_side, entry, stop, required=has_trade_context)
        self._review_reports(reasons, reports, instrument, now, max_report_age_seconds)

        veto = bool(reasons)
        if not evidence:
            evidence.append("risk_snapshot_checked")
        evidence.extend(reasons)
        summary = (
            "Risk veto: " + ", ".join(reasons)
            if veto else
            "Risk limits passed for the supplied snapshot; this report does not authorize a trade."
        )
        return make_report(
            self.agent_id,
            instrument,
            timeframe,
            "FLAT",
            1.0 if veto else 0.8,
            summary,
            evidence=tuple(evidence),
            invalidation=("account, market, or proposed-trade snapshot changes",),
            veto=veto,
            timestamp=now,
        )

    @staticmethod
    def _finite(value):
        try:
            return value is not None and math.isfinite(float(value))
        except (TypeError, ValueError, OverflowError):
            return False

    def _review_daily_loss(self, reasons, evidence, equity, daily_start_equity, limit, *, required=False):
        if daily_start_equity is None:
            if required:
                reasons.append("missing_daily_equity_snapshot")
            evidence.append("daily_loss_check=not_supplied")
            return
        if not self._finite(equity) or not self._finite(daily_start_equity) or float(daily_start_equity) <= 0:
            reasons.append("invalid_daily_equity_snapshot")
            return
        loss = max(0.0, (float(daily_start_equity) - float(equity)) / float(daily_start_equity))
        evidence.append(f"daily_loss_fraction={loss:.6f}")
        if self._finite(limit) and loss >= float(limit):
            reasons.append("daily_loss_limit")

    def _review_exposure(self, reasons, evidence, planned, trade_limit, open_risk, total_limit, *, required=False):
        if planned is None:
            if required:
                reasons.append("missing_planned_trade_risk")
            evidence.append("planned_trade_risk_check=not_supplied")
        elif not self._finite(planned) or float(planned) <= 0 or float(planned) > 0.02:
            reasons.append("invalid_planned_trade_risk")
        elif self._finite(trade_limit) and float(planned) > float(trade_limit):
            reasons.append("per_trade_risk_limit")

        if open_risk is None:
            if required:
                reasons.append("missing_open_risk_snapshot")
            evidence.append("open_exposure_check=not_supplied")
        elif not self._finite(open_risk) or float(open_risk) < 0:
            reasons.append("invalid_open_risk_snapshot")
        else:
            total = float(open_risk) + (float(planned) if self._finite(planned) and float(planned) > 0 else 0.0)
            evidence.append(f"total_risk_fraction={total:.6f}")
            if self._finite(total_limit) and total > float(total_limit):
                reasons.append("total_exposure_limit")

    def _review_margin(self, reasons, evidence, free_margin, margin_level, minimum, *, required=False):
        if free_margin is None and margin_level is None:
            if required:
                reasons.append("missing_margin_snapshot")
            evidence.append("margin_check=not_supplied")
            return
        if not self._finite(free_margin) or float(free_margin) <= 0 or not self._finite(margin_level) or float(margin_level) <= 0:
            reasons.append("invalid_margin_snapshot")
            return
        evidence.append(f"free_margin={float(free_margin):.6f}")
        evidence.append(f"margin_level_percent={float(margin_level):.4f}")
        if self._finite(minimum) and float(margin_level) < float(minimum):
            reasons.append("margin_level_too_low")

    def _review_stop(self, reasons, evidence, side, entry, stop, *, required=False):
        if side is None and entry is None and stop is None:
            if required:
                reasons.append("missing_protective_stop")
            evidence.append("proposed_stop_check=not_supplied")
            return
        if side not in ("LONG", "SHORT") or not self._finite(entry) or not self._finite(stop):
            reasons.append("invalid_proposed_trade_snapshot")
        elif not validate_stop(side, float(entry), float(stop)):
            reasons.append("stop_not_protective")
        else:
            evidence.append(f"protective_stop_valid={side}")

    def _review_reports(self, reasons, reports, instrument, now, max_age):
        if not isinstance(max_age, int) or max_age < 1:
            reasons.append("invalid_report_freshness_limit")
            return
        try:
            report_list = list(reports)
        except TypeError:
            reasons.append("invalid_agent_reports")
            return
        for report in report_list:
            if not isinstance(report, AgentReport):
                reasons.append("invalid_agent_report")
                continue
            if report.instrument != instrument:
                reasons.append(f"agent_report_instrument_mismatch:{report.agent_id}")
            if not report.is_fresh(now, max_age):
                reasons.append(f"stale_or_future_agent_report:{report.agent_id}")
            if report.veto:
                reasons.append(f"upstream_risk_veto:{report.agent_id}")

    def _review_snapshot_times(self, reasons, evidence, account_time, market_time, max_age, now, *, required=False):
        if not isinstance(max_age, int) or max_age < 1:
            reasons.append("invalid_snapshot_freshness_limit")
            return
        for name, snapshot_time in (("account", account_time), ("market", market_time)):
            if snapshot_time is None:
                if required:
                    reasons.append(f"missing_{name}_snapshot_time")
                evidence.append(f"{name}_snapshot_time=not_supplied")
                continue
            if not isinstance(snapshot_time, datetime) or snapshot_time.tzinfo is None:
                reasons.append(f"invalid_{name}_snapshot_time")
                continue
            age = (now.astimezone(snapshot_time.tzinfo) - snapshot_time).total_seconds()
            if age < 0:
                # MT5 timestamps quotes to whole seconds and its server clock
                # can lead the local UTC clock by a fraction of a second.
                if age >= -2.0:
                    evidence.append(f"{name}_snapshot_clock_skew_seconds={-age:.3f}")
                    evidence.append(f"{name}_snapshot_age_seconds=0.000")
                else:
                    reasons.append(f"future_{name}_snapshot")
            elif age > max_age:
                reasons.append(f"stale_{name}_snapshot")
            else:
                evidence.append(f"{name}_snapshot_age_seconds={age:.3f}")
