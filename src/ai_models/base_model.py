import joblib
import pandas as pd
import numpy as np
import os
from src.data_pipeline.features import FeatureEngineer

class AITrendStrategy:
    """
    This class handles the 'Brain':
    1. Loads the AI Model and Scaler.
    2. Processes raw market data.
    3. Generates BUY/SELL signals based on confidence.
    """
    
    def __init__(self, model_path, scaler_path, confidence_threshold=0.52):
        self.confidence_threshold = confidence_threshold
        self.feature_engine = FeatureEngineer()
        
        # Load the Model and Scaler
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"❌ Assets not found at {model_path} or {scaler_path}")
            
        print(f"🧠 Strategy Initialized. Threshold: {self.confidence_threshold*100}%")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def analyze_market(self, df):
        """
        Takes raw MT5 data, adds indicators, scales it, and asks the AI.
        Returns: ('buy'/'sell'/None, probability)
        """
        # 1. Feature Engineering (Must match training exactly)
        df = self.feature_engine.add_indicators(df)
        
        # 2. Define Columns (Must match training exactly)
        cols_to_scale = [
            'open', 'high', 'low', 'close', 'tick_volume', 
            'SMA_50', 'RSI', 'Log_Returns', 'Volatility',
            'Return_Lag1', 'Return_Lag2', 'Return_Lag3',
            'Hour', 'DayOfWeek'
        ]
        
        try:
            # Create a copy to scale
            df_scaled = df.copy()
            df_scaled[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
        except Exception as e:
            print(f"⚠️ Strategy Scaling Error: {e}")
            return None, 0.0

        # 3. Prepare Input (Last Row)
        last_row = df_scaled.tail(1)[cols_to_scale]
        
        # 4. Predict
        # predict_proba returns [[prob_sell, prob_buy]]
        probs = self.model.predict_proba(last_row)[0]
        prob_sell = probs[0]
        prob_buy = probs[1]
        
        # 5. Decision Logic
        if prob_buy > self.confidence_threshold:
            return "buy", prob_buy
        elif prob_sell > self.confidence_threshold:
            return "sell", prob_sell
        
        # Signal is too weak
        return None, 0.0