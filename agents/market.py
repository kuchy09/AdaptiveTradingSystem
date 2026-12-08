"""Technical and deterministic market-intelligence agents."""

from __future__ import annotations

import pandas as pd
from datetime import datetime

from agents._base import make_report
from infrastructure.analysis.indicators import add_indicators
from infrastructure.analysis.regime import classify_regime
from infrastructure.analysis.structure import confirmed_swings, latest_levels


class TechnicalAgent:
    agent_id = "technical"

    def analyze(self, candles, instrument="XAUUSD", timeframe="H1", now: datetime | None = None):
        frame = add_indicators(candles)
        last = frame.iloc[-1]
        if any(pd.isna(last[name]) for name in ("ema_fast", "ema_slow", "rsi", "atr")):
            return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0, "Indicator warm-up is incomplete.", evidence=("insufficient_history",), timestamp=now)
        long = last.ema_fast > last.ema_slow and 50 <= last.rsi < 70
        short = last.ema_fast < last.ema_slow and 30 < last.rsi <= 50
        signal = "LONG" if long else "SHORT" if short else "FLAT"
        strength = min(abs(float(last.ema_fast - last.ema_slow)) / float(last.atr), 2.0) / 2.0
        confidence = min(0.9, 0.5 + strength * 0.4) if signal != "FLAT" else 0.35
        return make_report(
            self.agent_id, instrument, timeframe, signal, confidence,
            f"Trailing EMA alignment and RSI produced {signal}.",
            evidence=(f"ema_fast={last.ema_fast:.5f}", f"ema_slow={last.ema_slow:.5f}", f"rsi={last.rsi:.2f}", f"atr={last.atr:.5f}"),
            invalidation=("EMA alignment changes", "RSI leaves the supporting range"),
            timestamp=now,
        )


class MarketIntelligenceAgent:
    """Describe trailing regime, volatility, and only fully confirmed structure."""

    agent_id = "market_intelligence"
    feature_definition_version = "market-intel-v1"
    timeframe_minutes = {"M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}

    def __init__(
        self, *, trend_threshold=0.8, volatility_transition_multiple=1.5,
        volatility_window=30, realized_volatility_window=20,
        swing_left=3, swing_right=3,
    ):
        if swing_left < 1 or swing_right < 1:
            raise ValueError("Swing confirmation bars must be positive.")
        self.trend_threshold = trend_threshold
        self.volatility_transition_multiple = volatility_transition_multiple
        self.volatility_window = volatility_window
        self.realized_volatility_window = realized_volatility_window
        self.swing_left = swing_left
        self.swing_right = swing_right

    def analyze(self, candles, instrument="XAUUSD", timeframe="H1", now: datetime | None = None):
        frame = classify_regime(
            candles,
            trend_threshold=self.trend_threshold,
            volatility_transition_multiple=self.volatility_transition_multiple,
            volatility_window=self.volatility_window,
            realized_volatility_window=self.realized_volatility_window,
        )
        last = frame.iloc[-1]
        current_time = last.time
        close = float(last.close)
        atr = float(last.atr) if pd.notna(last.atr) and last.atr > 0 else None
        regime = str(last.regime)
        volatility = str(last.volatility_regime)
        signal = "LONG" if regime == "TREND_UP" else "SHORT" if regime == "TREND_DOWN" else "FLAT"

        swings = confirmed_swings(frame, left=self.swing_left, right=self.swing_right)
        confirmed = swings[pd.to_datetime(swings.confirmed_at, utc=True) <= current_time]
        levels = latest_levels(confirmed, as_of=current_time)
        evidence = [
            f"feature_version={self.feature_definition_version}",
            f"regime={regime}",
            f"volatility_regime={volatility}",
            f"volatility_transition={bool(last.volatility_transition)}",
            f"last_candle_utc={current_time.isoformat()}",
            f"history_bars={len(frame)}",
            f"close={close:.5f}",
            f"trend_strength={last.trend_strength:.5f}" if pd.notna(last.trend_strength) else "trend_strength=unavailable",
            f"rsi={last.rsi:.2f}" if pd.notna(last.rsi) else "rsi=unavailable",
            f"atr={atr:.5f}" if atr is not None else "atr=unavailable",
            f"realized_volatility={last.realized_volatility:.8f}" if pd.notna(last.realized_volatility) else "realized_volatility=unavailable",
            f"atr_fraction={last.atr_fraction:.8f}" if pd.notna(last.atr_fraction) else "atr_fraction=unavailable",
            f"confirmed_swings={len(confirmed)}",
        ]

        def add_level_context(kind: str, label: str, level_price):
            if level_price is None:
                evidence.append(f"{label}=unavailable")
                return None
            candidates = confirmed[confirmed.kind == kind]
            if candidates.empty:
                evidence.append(f"{label}=unavailable")
                return None
            pivot = candidates.iloc[-1]
            confirmed_time = pd.to_datetime(pivot.confirmed_at, utc=True)
            matching_indexes = frame.index[frame.time == confirmed_time]
            age_bars = len(frame) - 1 - int(matching_indexes[-1]) if len(matching_indexes) else None
            distance_atr = (close - float(level_price)) / atr if atr else None
            evidence.append(f"{label}={float(level_price):.5f}")
            evidence.append(f"{label}_pivot_utc={pd.to_datetime(pivot.pivot_at, utc=True).isoformat()}")
            evidence.append(f"{label}_confirmed_utc={confirmed_time.isoformat()}")
            evidence.append(f"{label}_age_bars={age_bars}" if age_bars is not None else f"{label}_age_bars=unavailable")
            evidence.append(f"{label}_distance_atr={distance_atr:+.3f}" if distance_atr is not None else f"{label}_distance_atr=unavailable")
            return distance_atr

        support_distance = add_level_context("LOW", "support", levels["support"])
        resistance_distance = add_level_context("HIGH", "resistance", levels["resistance"])
        interval = self.timeframe_minutes.get(timeframe)
        gap_count = int((frame.time.diff().dropna() > pd.Timedelta(minutes=interval)).sum()) if interval else None
        evidence.append(f"gaps_over_nominal_interval={gap_count}" if gap_count is not None else "gaps_over_nominal_interval=not_applicable")

        if signal in {"LONG", "SHORT"} and pd.notna(last.trend_strength):
            excess_strength = max(0.0, abs(float(last.trend_strength)) - self.trend_threshold)
            confidence = min(0.8, 0.55 + 0.1 * excess_strength)
            opposing_distance = -resistance_distance if signal == "LONG" and resistance_distance is not None else support_distance if signal == "SHORT" else None
            if opposing_distance is not None and 0 <= opposing_distance <= 0.5:
                confidence = max(0.55, confidence - 0.05)
        else:
            confidence = 0.25 if regime in {"UNKNOWN", "TRANSITION"} else 0.4

        return make_report(
            self.agent_id, instrument, timeframe, signal, confidence,
            f"{self.feature_definition_version} context at {current_time.isoformat()}: {regime}; volatility {volatility}. This is descriptive market context, not an entry instruction.",
            evidence=evidence,
            invalidation=("Trailing regime classification changes", "Confirmed support or resistance is broken", "Input candle history is revised"),
            timestamp=now,
        )
