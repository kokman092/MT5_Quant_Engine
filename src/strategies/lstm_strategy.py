import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
import os
from .base_strategy import BaseStrategy
from ..config import Config

class LSTMStrategy(BaseStrategy):
    def __init__(self, model_path=None, scaler_path=None):
        self.model_path = model_path or Config.MODEL_PATH
        self.scaler_path = scaler_path or Config.SCALER_PATH
        self.model = None
        self.scaler = None
        self.load_resources()

    def load_resources(self):
        """Loads the trained model and scaler."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Model or Scaler not found at {self.model_path} / {self.scaler_path}")
            
        print("🧠 Loading AI Model...")
        self.model = load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        print("✅ Model & Scaler Loaded.")

    def prepare_input(self, df: pd.DataFrame):
        """
        Prepares the input data for the LSTM model.
        Expects a DataFrame with the necessary features.
        """
        # Get the last 60 rows
        last_60 = df.tail(60)
        
        if len(last_60) < 60:
            print(f"⚠️ Not enough data for prediction. Need 60 rows, got {len(last_60)}")
            return None
            
        # Select strictly the feature columns used in training
        feature_cols = ['open', 'high', 'low', 'close', 'tick_volume', 
                        'SMA_50', 'SMA_200', 'RSI', 'MACD', 'MACD_Signal']
        
        try:
            # Scale Data
            scaled_data = self.scaler.transform(last_60[feature_cols])
        except ValueError as e:
            print(f"⚠️ Scaling Error: {e}")
            return None
        
        input_data = scaled_data
        
        # Reshape to (1, 60, 10)
        input_data = np.reshape(input_data, (1, 60, len(feature_cols)))
        return input_data

    def analyze(self, df: pd.DataFrame):
        """
        Predicts the next move based on the input dataframe.
        """
        ai_input = self.prepare_input(df)
        
        if ai_input is None:
            return "hold", 0.0

        # Predict
        prediction = self.model.predict(ai_input, verbose=0)[0][0]
        
        # Logic
        if prediction > 0.60:
            return "buy", prediction
        elif prediction < 0.40:
            return "sell", prediction
        else:
            return "hold", prediction
