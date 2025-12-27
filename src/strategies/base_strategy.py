from abc import ABC, abstractmethod
import pandas as pd

class BaseStrategy(ABC):
    """
    Abstract base class for all trading strategies.
    Ensures that every strategy implements an `analyze` method.
    """
    
    @abstractmethod
    def analyze(self, data: pd.DataFrame):
        """
        Analyzes the data and returns a trading signal.
        
        Args:
            data (pd.DataFrame): The input market data (candles, indicators).
            
        Returns:
            dict or str: The trading signal (e.g., "buy", "sell", "hold")
                         or a dict with more details (signal, confidence, etc.).
        """
        pass
