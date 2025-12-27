import joblib
import pandas as pd
import numpy as np
import os
from src.data_pipeline.features import FeatureEngineer

class AITrendStrategy:
    """
    The 'Brain' of the bot.
    It loads the model, processes data, and decides to Buy or Sell.
    """
    
    def __init__(self, model_path, scaler_path, confidence_threshold=0.52):
        self.confidence_threshold = confidence_threshold
        self.feature_engine = FeatureEngineer()
        
        # Load Model & Scaler
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            raise FileNotFoundError(f"❌ Assets not found: {model_path} or {scaler_path}")
            
        print(f"🧠 Strategy Initialized. Threshold: {self.confidence_threshold*100}%")
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def analyze_market(self, df):
        """
        Input: Raw MT5 Dataframe
        Output: Signal ('buy'/'sell'/None), Probability (float)
        """
        # 1. Add Indicators
        df = self.feature_engine.add_indicators(df)
        
        # 2. Scale Data (Must match training columns exactly)
        cols_to_scale = [
            'open', 'high', 'low', 'close', 'tick_volume', 
            'SMA_50', 'RSI', 'Log_Returns', 'Volatility',
            'Return_Lag1', 'Return_Lag2', 'Return_Lag3',
            'Hour', 'DayOfWeek'
        ]
        
        try:
            df_scaled = df.copy()
            df_scaled[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
        except Exception as e:
            print(f"⚠️ Scaling Error: {e}")
            return None, 0.0

        # 3. Prepare Last Row for Prediction
        last_row = df_scaled.tail(1)[cols_to_scale]
        
        # 4. Predict
        probs = self.model.predict_proba(last_row)[0]
        prob_sell, prob_buy = probs[0], probs[1]
        
        # 5. Return Signal
        if prob_buy > self.confidence_threshold:
            return "buy", prob_buy
        elif prob_sell > self.confidence_threshold:
            return "sell", prob_sell
        
        return None, 0.0