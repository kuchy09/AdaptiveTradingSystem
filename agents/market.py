"""Technical and deterministic market-intelligence agents."""

from __future__ import annotations

import pandas as pd

from agents._base import make_report
from infrastructure.analysis.indicators import add_indicators
from infrastructure.analysis.regime import classify_regime


class TechnicalAgent:
    agent_id = "technical"

    def analyze(self, candles, instrument="XAUUSD", timeframe="H1"):
        frame = add_indicators(candles)
        last = frame.iloc[-1]
        if any(pd.isna(last[name]) for name in ("ema_fast", "ema_slow", "rsi", "atr")):
            return make_report(self.agent_id, instrument, timeframe, "FLAT", 0.0, "Indicator warm-up is incomplete.", evidence=("insufficient_history",))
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
        )


class MarketIntelligenceAgent:
    agent_id = "market_intelligence"

    def analyze(self, candles, instrument="XAUUSD", timeframe="H1"):
        frame = classify_regime(candles)
        last = frame.iloc[-1]
        regime = str(last.regime)
        signal = "LONG" if regime == "TREND_UP" else "SHORT" if regime == "TREND_DOWN" else "FLAT"
        confidence = 0.7 if signal != "FLAT" else 0.25 if regime in ("UNKNOWN", "TRANSITION") else 0.4
        return make_report(
            self.agent_id, instrument, timeframe, signal, confidence,
            f"Deterministic market regime: {regime}.",
            evidence=(f"regime={regime}", f"volatility={last.volatility_regime}", f"volatility_transition={bool(last.volatility_transition)}"),
            invalidation=("Trailing regime classification changes",),
        )
