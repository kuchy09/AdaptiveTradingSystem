"""Strategy selector returns a recommendation, never an order."""

from agents._base import make_report


class StrategySelectionAgent:
    agent_id = "strategy_selection"

    def select(self, regime: str, instrument="XAUUSD", timeframe="H1"):
        mapping = {
            "TREND_UP": ("LONG", "trend_following"),
            "TREND_DOWN": ("SHORT", "trend_following"),
            "RANGE": ("FLAT", "mean_reversion_research_only"),
            "TRANSITION": ("FLAT", "no_trade_transition"),
            "UNKNOWN": ("FLAT", "no_trade_insufficient_history"),
        }
        signal, strategy = mapping.get(regime, ("FLAT", "no_trade_unknown_regime"))
        return make_report(self.agent_id, instrument, timeframe, signal, 0.55 if signal != "FLAT" else 0.2,
                           f"Strategy candidate: {strategy}.", evidence=(f"regime={regime}", f"strategy={strategy}"))
