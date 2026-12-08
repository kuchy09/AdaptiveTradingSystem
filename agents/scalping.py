"""M1/M5 scalping setup detector; emits candidate reports and never places orders."""

from __future__ import annotations

import math
from datetime import datetime

import pandas as pd

from agents._base import make_report
from core.contracts import AgentReport, utc_now
from infrastructure.analysis.indicators import add_indicators


class ScalpingAgent:
    """Detect a short-horizon trend pullback/reclaim setup on completed M1 or M5 bars.

    A directional setup requires aligned market and technical reports, a fresh
    risk pass with low spread/ATR, and a short EMA reclaim with momentum. This
    is a rule-based research signal, not a calibrated probability or order.
    """

    agent_id = "scalping"
    timeframes = ("M1", "M5")
    feature_definition_version = "scalping-m1-m5-v3"

    def __init__(self, *, max_spread_to_atr=0.08, max_market_snapshot_age_seconds=30,
                 max_report_age_seconds=600, min_history_bars=40,
                 allow_range_signals=False):
        if (isinstance(max_spread_to_atr, bool) or not isinstance(max_spread_to_atr, (int, float))
                or not math.isfinite(max_spread_to_atr) or not 0 < max_spread_to_atr <= 0.2):
            raise ValueError("max_spread_to_atr must be finite and in (0, 0.2]")
        if not isinstance(max_market_snapshot_age_seconds, int) or max_market_snapshot_age_seconds < 1:
            raise ValueError("max_market_snapshot_age_seconds must be a positive integer")
        if not isinstance(max_report_age_seconds, int) or max_report_age_seconds < 1:
            raise ValueError("max_report_age_seconds must be a positive integer")
        if not isinstance(min_history_bars, int) or min_history_bars < 30:
            raise ValueError("min_history_bars must be an integer >= 30")
        if not isinstance(allow_range_signals, bool):
            raise ValueError("allow_range_signals must be a boolean")
        self.max_spread_to_atr = float(max_spread_to_atr)
        self.max_market_snapshot_age_seconds = max_market_snapshot_age_seconds
        self.max_report_age_seconds = max_report_age_seconds
        self.min_history_bars = min_history_bars
        self.allow_range_signals = allow_range_signals

    def analyze(
        self,
        candles,
        *,
        instrument="XAUUSD",
        timeframe="M5",
        market_report: AgentReport | None = None,
        technical_report: AgentReport | None = None,
        risk_report: AgentReport | None = None,
        predictive_report: AgentReport | None = None,
        now: datetime | None = None,
    ):
        if not isinstance(instrument, str) or not instrument.strip() or not isinstance(timeframe, str) or not timeframe.strip():
            safe_instrument = instrument if isinstance(instrument, str) and instrument.strip() else "XAUUSD"
            safe_timeframe = timeframe if isinstance(timeframe, str) and timeframe.strip() else "M1"
            return self._flat(safe_instrument, safe_timeframe, "invalid_scalping_context")
        if now is None:
            now = utc_now()
        if not isinstance(now, datetime) or now.tzinfo is None:
            return self._flat(instrument, timeframe, "invalid_review_timestamp")
        if timeframe not in self.timeframes:
            return self._flat(instrument, timeframe, "scalping_requires_M1_or_M5")

        for name, report, agent_id in (
            ("market", market_report, "market_intelligence"),
            ("technical", technical_report, "technical"),
            ("risk", risk_report, "risk"),
        ):
            error = self._report_error(report, agent_id, instrument, timeframe, now)
            if error:
                return self._flat(instrument, timeframe, f"{name}_{error}")
        if risk_report.veto:
            return self._flat(instrument, timeframe, "risk_veto")
        if risk_report.signal != "FLAT" or risk_report.confidence < 0.5:
            return self._flat(instrument, timeframe, "risk_report_not_passing")

        regime = self._evidence(market_report, "regime")
        volatility = self._evidence(market_report, "volatility_regime")
        transition = self._evidence(market_report, "volatility_transition")
        range_mode = self.allow_range_signals and regime == "RANGE"
        if (regime not in {"TREND_UP", "TREND_DOWN"} and not range_mode) or transition != "False":
            return self._flat(instrument, timeframe, "market_regime_not_scalpable", regime, volatility)
        if volatility not in {"LOW", "NORMAL"} and not range_mode:
            return self._flat(instrument, timeframe, "volatility_not_scalpable", regime, volatility)

        desired = (technical_report.signal if range_mode else
                   "LONG" if regime == "TREND_UP" else "SHORT")
        range_reversal = False
        support_distance = self._finite_evidence(market_report, "support_distance_atr")
        resistance_distance = self._finite_evidence(market_report, "resistance_distance_atr")
        if range_mode and desired not in {"LONG", "SHORT"}:
            # With no technical direction in a range, allow only a confirmed
            # candle bounce close to the market agent's confirmed level.
            support = self._finite_evidence(market_report, "support")
            resistance = self._finite_evidence(market_report, "resistance")
            if (support is not None and support_distance is not None
                    and -0.05 <= support_distance <= 0.25):
                desired = "LONG"
                range_reversal = True
            elif (resistance is not None and resistance_distance is not None
                  and -0.25 <= resistance_distance <= 0.05):
                desired = "SHORT"
                range_reversal = True
        if desired not in {"LONG", "SHORT"}:
            return self._flat(instrument, timeframe, "directional_context_missing", regime, volatility)
        if not range_mode and (market_report.signal != desired or market_report.confidence < 0.55):
            return self._flat(instrument, timeframe, "market_report_conflicts_with_regime", regime, volatility)
        technical_threshold = 0.50 if range_mode else 0.55
        if (not range_reversal and
                (technical_report.signal != desired or technical_report.confidence < technical_threshold)):
            return self._flat(instrument, timeframe, "technical_confirmation_missing_or_conflicting", regime, volatility)

        spread_ratio = self._finite_evidence(risk_report, "spread_to_atr")
        market_age = self._finite_evidence(risk_report, "market_snapshot_age_seconds")
        if spread_ratio is None:
            return self._flat(instrument, timeframe, "risk_spread_to_atr_unavailable", regime, volatility)
        if market_age is None or market_age < 0 or market_age > self.max_market_snapshot_age_seconds:
            return self._flat(instrument, timeframe, "risk_market_snapshot_stale", regime, volatility)
        if spread_ratio > self.max_spread_to_atr:
            return self._flat(instrument, timeframe, "scalping_spread_too_wide", regime, volatility,
                              f"spread_to_atr={spread_ratio:.6f}")

        if predictive_report is not None:
            error = self._report_error(predictive_report, "predictive", instrument, timeframe, now)
            if error:
                return self._flat(instrument, timeframe, f"predictive_{error}", regime, volatility)
            if (predictive_report.signal in {"LONG", "SHORT"} and predictive_report.confidence >= 0.55
                    and predictive_report.signal != desired):
                return self._flat(instrument, timeframe, "predictive_confirmation_conflicts", regime, volatility)

        try:
            frame = add_indicators(
                candles, ema_fast=5, ema_slow=13, rsi_period=7,
                atr_period=14, volatility_window=14,
            )
        except (TypeError, ValueError, KeyError) as exc:
            return self._flat(instrument, timeframe, f"invalid_candle_history:{type(exc).__name__}", regime, volatility)
        if len(frame) < self.min_history_bars:
            return self._flat(instrument, timeframe, "insufficient_completed_history", regime, volatility)

        previous, last = frame.iloc[-2], frame.iloc[-1]
        required = ("ema_fast", "ema_slow", "rsi", "atr")
        if any(pd.isna(last[key]) or pd.isna(previous[key]) for key in required):
            return self._flat(instrument, timeframe, "indicator_warmup_incomplete", regime, volatility)
        atr = float(last.atr)
        if not math.isfinite(atr) or atr <= 0:
            return self._flat(instrument, timeframe, "invalid_atr", regime, volatility)

        close = float(last.close)
        prior_close = float(previous.close)
        fast, slow = float(last.ema_fast), float(last.ema_slow)
        prior_fast = float(previous.ema_fast)
        rsi = float(last.rsi)
        momentum = close - float(frame.close.iloc[-4])
        extension_atr = abs(close - fast) / atr
        reclaim_long = prior_close <= prior_fast and close > fast
        reclaim_short = prior_close >= prior_fast and close < fast
        if range_reversal:
            support = self._finite_evidence(market_report, "support")
            resistance = self._finite_evidence(market_report, "resistance")
            if desired == "LONG":
                long_setup = (support is not None and support_distance is not None
                              and -0.05 <= support_distance <= 0.25
                              and close >= support - 0.05 * atr
                              and float(last.low) <= support + 0.15 * atr
                              and close > prior_close and close > float(last.open)
                              and rsi <= 60)
                short_setup = False
            else:
                short_setup = (resistance is not None and resistance_distance is not None
                               and -0.25 <= resistance_distance <= 0.05
                               and close <= resistance + 0.05 * atr
                               and float(last.high) >= resistance - 0.15 * atr
                               and close < prior_close and close < float(last.open)
                               and rsi >= 40)
                long_setup = False
        elif range_mode:
            long_setup = (desired == "LONG" and fast > slow and close > fast
                          and momentum > 0 and extension_atr <= 0.75)
            short_setup = (desired == "SHORT" and fast < slow and close < fast
                           and momentum < 0 and extension_atr <= 0.75)
        else:
            long_setup = (desired == "LONG" and fast > slow and 50 <= rsi < 70
                          and reclaim_long and momentum > 0 and extension_atr <= 0.5)
            short_setup = (desired == "SHORT" and fast < slow and 30 < rsi <= 50
                           and reclaim_short and momentum < 0 and extension_atr <= 0.5)
        if not (long_setup or short_setup):
            return self._flat(instrument, timeframe, "no_scalping_setup", regime, volatility,
                              f"spread_to_atr={spread_ratio:.6f}")

        signal = desired
        momentum_atr = abs(momentum) / atr
        score = min(0.75, 0.55 + min(0.10, abs(fast - slow) / atr * 0.04)
                    + min(0.10, momentum_atr * 0.03))
        evidence = [
            f"feature_version={self.feature_definition_version}",
            f"strategy={'range_reversal_demo' if range_reversal else 'range_momentum_demo' if range_mode else 'scalp_trend_pullback_reclaim'}", f"regime={regime}",
            f"volatility_regime={volatility}", f"signal={signal}",
            f"last_completed_candle_utc={last.time.isoformat()}",
            f"ema5={fast:.6f}", f"ema13={slow:.6f}", f"rsi7={rsi:.3f}",
            f"atr14={atr:.6f}", f"momentum_3bar_atr={momentum_atr:.4f}",
            f"ema_extension_atr={extension_atr:.4f}",
            f"spread_to_atr={spread_ratio:.6f}", f"risk_gate=passed",
        ]
        if range_reversal:
            evidence.extend((f"support_distance_atr={support_distance:+.4f}"
                             if desired == "LONG" else
                             f"resistance_distance_atr={resistance_distance:+.4f}",
                             "entry_confirmation=completed_rejection_candle"))
        return make_report(
            self.agent_id, instrument, timeframe, signal, score,
            (f"{timeframe} range-reversal demo setup detected for {signal}; candidate only, not an order."
             if range_reversal else
             f"{timeframe} range-momentum demo setup detected for {signal}; candidate only, not an order."
             if range_mode else
             f"{timeframe} trend pullback/reclaim setup detected for {signal}; candidate only, not an order."),
            evidence=evidence,
            invalidation=(f"Next completed {timeframe} candle breaks the reclaim", "Trend regime changes",
                          "Risk veto, spread limit, or volatility filter fails"),
            timestamp=now,
        )

    def _report_error(self, report, agent_id, instrument, timeframe, now):
        if not isinstance(report, AgentReport):
            return f"{agent_id}_report_missing"
        if report.agent_id != agent_id:
            return f"{agent_id}_report_invalid"
        if report.instrument != instrument or report.timeframe != timeframe:
            return f"{agent_id}_report_context_mismatch"
        if not report.is_fresh(now, self.max_report_age_seconds):
            return f"{agent_id}_report_stale_or_future"
        if report.veto and agent_id != "risk":
            return f"{agent_id}_report_veto"
        return None

    @staticmethod
    def _evidence(report, key):
        prefix = f"{key}="
        return next((item[len(prefix):] for item in report.evidence if item.startswith(prefix)), None)

    @classmethod
    def _finite_evidence(cls, report, key):
        value = cls._evidence(report, key)
        if value in (None, "unavailable"):
            return None
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    def _flat(self, instrument, timeframe, reason, regime=None, volatility=None, *details):
        evidence = [f"strategy=scalp_trend_pullback_reclaim", reason]
        if regime is not None:
            evidence.append(f"regime={regime}")
        if volatility is not None:
            evidence.append(f"volatility_regime={volatility}")
        evidence.extend(details)
        return make_report(
            self.agent_id, instrument, timeframe, "FLAT", 0.0,
            f"No scalping setup selected: {reason}.", evidence=evidence,
            invalidation=("Required fresh matching-timeframe market, technical, and risk conditions pass",),
        )
