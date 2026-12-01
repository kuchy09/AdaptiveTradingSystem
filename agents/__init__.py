"""Independent analysis agents returning the shared AgentReport contract."""

from agents.market import MarketIntelligenceAgent, TechnicalAgent
from agents.news import NewsAgent, NewsSocialIntelligenceAgent
from agents.predictive import PredictiveAgent
from agents.risk import RiskAgent
from agents.scalping import ScalpingAgent
from agents.strategy import StrategySelectionAgent

__all__ = ["MarketIntelligenceAgent", "TechnicalAgent", "NewsAgent", "NewsSocialIntelligenceAgent", "PredictiveAgent", "RiskAgent", "ScalpingAgent", "StrategySelectionAgent"]
