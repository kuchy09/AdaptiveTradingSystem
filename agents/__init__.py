"""Independent analysis agents returning the shared AgentReport contract."""

from agents.market import MarketIntelligenceAgent, TechnicalAgent
from agents.news import NewsAgent
from agents.predictive import PredictiveAgent
from agents.risk import RiskAgent
from agents.strategy import StrategySelectionAgent

__all__ = ["MarketIntelligenceAgent", "TechnicalAgent", "NewsAgent", "PredictiveAgent", "RiskAgent", "StrategySelectionAgent"]
