"""Regime-aware strategy selection; produces a recommendation, never an order."""

from __future__ import annotations

from datetime import datetime

from agents._base import make_report
from core.contracts import AgentReport, utc_now


class StrategySelectionAgent:
    agent_id = "strategy_selection"
    directional_confidence_floor = 0.55

    def select(
        self,
        regime=None,
        instrument=None,
        timeframe=None,
        *,
        market_report: AgentReport | None = None,
        technical_report: AgentReport | None = None,
        predictive_report: AgentReport | None = None,
        risk_report: AgentReport | None = None,
        volatility_regime=None,
        volatility_transition=None,
        now: datetime | None = None,
        max_report_age_seconds=600,
    ):
        """Choose a strategy only from fresh, matching market/technical/risk context.

        `regime` remains accepted for compatibility, but a direction is never
        recommended from a regime string alone. Range conditions select only
        a non-directional research candidate.
        """
        if now is None:
            now = utc_now()
        elif not isinstance(now, datetime) or now.tzinfo is None:
            return self._no_trade(
                instrument or "XAUUSD", timeframe or "H1", regime,
                ["invalid_strategy_review_timestamp"],
            )
        if not isinstance(max_report_age_seconds, int) or max_report_age_seconds < 1:
            return self._no_trade(
                instrument or "XAUUSD", timeframe or "H1", regime,
                ["invalid_report_freshness_limit"],
            )
        if isinstance(regime, AgentReport) and market_report is None:
            market_report, regime = regime, None
        instrument = instrument or (market_report.instrument if isinstance(market_report, AgentReport) else "XAUUSD")
        timeframe = timeframe or (market_report.timeframe if isinstance(market_report, AgentReport) else "H1")
        if not isinstance(instrument, str) or not instrument.strip() or not isinstance(timeframe, str) or not timeframe.strip():
            return self._no_trade("XAUUSD", "H1", regime, ["invalid_strategy_context"])

        errors = []
        if not isinstance(market_report, AgentReport) or market_report.agent_id != "market_intelligence":
            errors.append("missing_market_intelligence_report")
        else:
            errors.extend(self._context_errors(market_report, instrument, timeframe, now, max_report_age_seconds))
            report_regime = self._evidence_value(market_report, "regime")
            report_volatility = self._evidence_value(market_report, "volatility_regime")
            report_transition = self._evidence_value(market_report, "volatility_transition")
            if regime is not None and report_regime is not None and regime != report_regime:
                errors.append("regime_argument_report_mismatch")
            regime = report_regime or regime
            volatility_regime = report_volatility if volatility_regime is None else volatility_regime
            if volatility_transition is None and report_transition is not None:
                volatility_transition = report_transition.lower() == "true"

        if errors:
            return self._no_trade(instrument, timeframe, regime, errors)
        if not isinstance(regime, str):
            return self._no_trade(instrument, timeframe, regime, ["unknown_or_missing_regime"])
        if volatility_transition is not None and not isinstance(volatility_transition, bool):
            return self._no_trade(instrument, timeframe, regime, ["invalid_volatility_transition_flag"])
        if not isinstance(volatility_regime, str):
            return self._no_trade(instrument, timeframe, regime, ["unknown_or_missing_volatility_regime"])
        if regime not in {"TREND_UP", "TREND_DOWN", "RANGE", "TRANSITION", "UNKNOWN"}:
            return self._no_trade(instrument, timeframe, regime, ["unknown_or_missing_regime"])

        if regime == "TRANSITION" or volatility_transition is True:
            return self._no_trade(instrument, timeframe, regime, ["no_trade_transition"])
        if volatility_regime not in {"LOW", "NORMAL", "HIGH", "UNKNOWN"}:
            return self._no_trade(instrument, timeframe, regime, ["unknown_or_missing_volatility_regime"])
        if volatility_regime in {"HIGH", "UNKNOWN"}:
            return self._no_trade(instrument, timeframe, regime, [f"no_trade_volatility_{volatility_regime.lower()}"])

        if regime == "UNKNOWN":
            return self._no_trade(instrument, timeframe, regime, ["no_trade_insufficient_history"])
        if regime == "RANGE":
            return make_report(
                self.agent_id, instrument, timeframe, "FLAT", 0.35,
                "Selected mean-reversion research candidate for a range; no directional entry is proposed.",
                evidence=(f"regime={regime}", f"volatility_regime={volatility_regime}",
                          "strategy=mean_reversion_research_only", "directional_signal=FLAT"),
                invalidation=("Regime changes from RANGE", "Volatility becomes HIGH or UNKNOWN"),
                timestamp=now,
            )

        desired = "LONG" if regime == "TREND_UP" else "SHORT"
        strategy = "trend_following"
        if market_report.signal != desired or market_report.confidence < self.directional_confidence_floor:
            return self._no_trade(instrument, timeframe, regime, [
                "market_confirmation_missing_or_conflicting", f"regime_direction={desired}",
                f"market_signal={market_report.signal}",
            ])
        risk_errors = self._risk_errors(risk_report, instrument, timeframe, now, max_report_age_seconds)
        if risk_errors:
            return self._no_trade(instrument, timeframe, regime, risk_errors + ["strategy=trend_following"])
        technical_errors = self._context_errors(
            technical_report, instrument, timeframe, now, max_report_age_seconds,
            expected_agent="technical",
        )
        if technical_errors:
            return self._no_trade(instrument, timeframe, regime, technical_errors + ["strategy=trend_following"])
        if technical_report.signal != desired or technical_report.confidence < self.directional_confidence_floor:
            return self._no_trade(instrument, timeframe, regime, [
                "technical_confirmation_missing_or_conflicting",
                f"regime_direction={desired}", f"technical_signal={technical_report.signal}",
            ])

        evidence = [
            f"regime={regime}", f"volatility_regime={volatility_regime}",
            f"strategy={strategy}", f"selected_direction={desired}",
            f"technical_confirmation={technical_report.signal}",
            f"technical_confidence={technical_report.confidence:.4f}",
            "risk_gate=passed",
        ]
        confidence_inputs = [technical_report.confidence]
        if isinstance(market_report, AgentReport):
            evidence.append(f"market_confidence={market_report.confidence:.4f}")
            confidence_inputs.append(market_report.confidence)

        if predictive_report is not None:
            prediction_errors = self._context_errors(
                predictive_report, instrument, timeframe, now, max_report_age_seconds,
                expected_agent="predictive",
            )
            if prediction_errors:
                return self._no_trade(instrument, timeframe, regime, prediction_errors + ["strategy=trend_following"])
            if (predictive_report.signal in {"LONG", "SHORT"}
                    and predictive_report.confidence >= self.directional_confidence_floor):
                evidence.append(f"predictive_confirmation={predictive_report.signal}")
                evidence.append(f"predictive_confidence={predictive_report.confidence:.4f}")
                if predictive_report.signal != desired:
                    return self._no_trade(instrument, timeframe, regime, [
                        "predictive_confirmation_conflicts", f"regime_direction={desired}",
                        f"predictive_signal={predictive_report.signal}",
                    ])
                confidence_inputs.append(predictive_report.confidence)
            else:
                evidence.append(f"predictive_signal_not_directional={predictive_report.signal}")

        confidence = min(0.80, sum(confidence_inputs) / len(confidence_inputs))
        return make_report(
            self.agent_id, instrument, timeframe, desired, confidence,
            f"Selected {strategy} for {regime}; market and technical direction agree and the risk gate passed. This is a strategy candidate, not an order.",
            evidence=tuple(evidence),
            invalidation=("Market regime changes", "Technical confirmation changes", "Risk veto or volatility transition"),
            timestamp=now,
        )

    @staticmethod
    def _evidence_value(report, key):
        prefix = f"{key}="
        return next((item[len(prefix):] for item in report.evidence if item.startswith(prefix)), None)

    @staticmethod
    def _context_errors(report, instrument, timeframe, now, max_age, expected_agent=None):
        errors = []
        if not isinstance(report, AgentReport):
            return [f"missing_{expected_agent or 'context'}_report"]
        if expected_agent and report.agent_id != expected_agent:
            errors.append(f"invalid_{expected_agent}_report")
        if report.instrument != instrument:
            errors.append(f"{report.agent_id}_instrument_mismatch")
        if report.timeframe != timeframe:
            errors.append(f"{report.agent_id}_timeframe_mismatch")
        if not report.is_fresh(now, max_age):
            errors.append(f"stale_or_future_{report.agent_id}_report")
        if report.veto and report.agent_id != "risk":
            errors.append(f"upstream_veto:{report.agent_id}")
        return errors

    def _risk_errors(self, report, instrument, timeframe, now, max_age):
        errors = self._context_errors(
            report, instrument, timeframe, now, max_age, expected_agent="risk",
        )
        if errors:
            return errors
        if report.signal != "FLAT":
            errors.append("risk_report_must_be_nondirectional")
        if report.veto:
            errors.append("risk_veto")
        return errors

    def _no_trade(self, instrument, timeframe, regime, reasons):
        evidence = tuple(([f"regime={regime}"] if regime is not None else []) + reasons)
        return make_report(
            self.agent_id, instrument, timeframe, "FLAT", 0.0,
            "No strategy selected: " + ", ".join(reasons),
            evidence=evidence,
            invalidation=("Required fresh market, technical, or risk context becomes available",),
        )
