import pandas as pd
import numpy as np

class FeatureEngineer:
    """
    Adds professional-grade features: Lags, Volatility, and Time.
    """
    
    def add_indicators(self, df):
        df = df.copy()
        
        # --- 1. Basic Indicators ---
        df['SMA_50'] = df['close'].rolling(window=50).mean()
        df['RSI'] = self.calculate_rsi(df['close'], 14)
        
        # --- 2. LOG RETURNS (Better than raw price) ---
        # AI learns percentage changes better than "1.0850 vs 1.0900"
        df['Log_Returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # --- 3. VOLATILITY (Rolling Standard Deviation) ---
        # Helps AI know if the market is calm or crazy
        df['Volatility'] = df['Log_Returns'].rolling(window=20).std()

        # --- 4. LAG FEATURES (The "Memory" for Random Forest) ---
        # Give the model the returns of the last 3 candles directly
        df['Return_Lag1'] = df['Log_Returns'].shift(1)
        df['Return_Lag2'] = df['Log_Returns'].shift(2)
        df['Return_Lag3'] = df['Log_Returns'].shift(3)
        
        # --- 5. TIME FEATURES ---
        # Forex markets behave differently at 8 AM (London Open) vs 5 PM (NY Close)
        df['Hour'] = df['time'].dt.hour
        df['DayOfWeek'] = df['time'].dt.dayofweek # 0=Monday, 4=Friday

        # --- 6. TARGET (Next Candle Direction) ---
        df['Target'] = (df['close'].shift(-1) > df['close']).astype(int)

        # Drop rows with NaN (due to rolling windows and lags)
        # We need at least 50 rows for SMA + 1 row for Target
        df.dropna(inplace=True)
        
        return df

    def calculate_rsi(self, series, period):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))