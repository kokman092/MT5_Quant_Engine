import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import joblib
import os
from datetime import datetime

# IMPORTS FROM YOUR MODULES
from src.connectors.mt5_client import MT5Client
from src.data_pipeline.features import FeatureEngineer
from src.execution.order_manager import OrderManager
from src.execution.position_sizer import PositionSizer

# --- LIVE TRADING CONFIGURATION ---
SYMBOL = "BTCUSD."   # Ensure this matches your broker (with dot if needed)
TIMEFRAME = mt5.TIMEFRAME_H1
DEVIATION = 20
MAGIC_NUMBER = 999
RISK_PER_TRADE = 0.02  # Auto-calculate lots to risk 2% of balance

# STRATEGY SETTINGS
CONFIDENCE_THRESHOLD = 0.52  

# PATHS
MODEL_PATH = "models/production/rf_bot_v1.pkl"
SCALER_PATH = "models/scaler.pkl"

class AI_Trader_RF:
    def __init__(self):
        self.client = MT5Client()
        self.feature_engine = FeatureEngineer()
        
        # --- NEW: Initialize Execution Helpers ---
        # This is the part you were trying to add!
        self.order_manager = OrderManager(SYMBOL, deviation=DEVIATION, magic_number=MAGIC_NUMBER)
        self.position_sizer = PositionSizer(self.client, risk_per_trade=RISK_PER_TRADE)
        
        # Load Model & Scaler
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            raise FileNotFoundError("❌ Model or Scaler not found. Run 'train_rf.py' first.")
            
        print("🧠 Loading Random Forest Model...")
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        print(f"✅ Model Loaded. Threshold: {CONFIDENCE_THRESHOLD*100}% | Risk: {RISK_PER_TRADE*100}%")

    def get_live_data(self):
        """Fetches recent data to calculate indicators."""
        rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 500)
        
        if rates is None or len(rates) == 0:
            print("❌ Failed to fetch live data")
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        
        # 1. Add Indicators
        df = self.feature_engine.add_indicators(df)
        
        # 2. Scale Data
        cols_to_scale = [
            'open', 'high', 'low', 'close', 'tick_volume', 
            'SMA_50', 'RSI', 'Log_Returns', 'Volatility',
            'Return_Lag1', 'Return_Lag2', 'Return_Lag3',
            'Hour', 'DayOfWeek'
        ]
        
        try:
            df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
        except Exception as e:
            print(f"⚠️ Scaling Error: {e}")
            return None
            
        return df

    def prepare_input(self, df):
        """Selects the very last row (current market state) for prediction."""
        last_row = df.tail(1).copy()
        
        feature_cols = [
            'open', 'high', 'low', 'close', 'tick_volume', 
            'SMA_50', 'RSI', 'Log_Returns', 'Volatility',
            'Return_Lag1', 'Return_Lag2', 'Return_Lag3',
            'Hour', 'DayOfWeek'
        ]
        
        # Return as DataFrame (keeps column names to avoid warnings)
        return last_row[feature_cols]

    def execute_trade(self, direction, probability):
        """Calculates size and executes trade using helper classes."""
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is None: return

        # 1. Calculate Price & SL/TP Distances
        price = tick.ask if direction == "buy" else tick.bid
        
        # Dynamic SL distance: 500 pts for Crypto, 50 pts (0.0050) for Forex
        sl_points = 500.0 if "BTC" in SYMBOL else 0.0050
        
        sl = price - sl_points if direction == "buy" else price + sl_points
        tp = price + sl_points if direction == "buy" else price - sl_points
        
        # 2. ASK POSITION SIZER for the safe volume
        volume = self.position_sizer.get_lot_size(stop_loss_points=sl_points, symbol=SYMBOL)
        
        print(f"⚖️ Calculated Risk Volume: {volume} Lots (Risk: {RISK_PER_TRADE*100}%)")

        # 3. TELL ORDER MANAGER to execute
        result = self.order_manager.place_order(
            direction=direction,
            volume=volume,
            price=price,
            stop_loss=sl,
            take_profit=tp,
            probability=probability
        )
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"❌ Order Failed: {result.comment} (Code: {result.retcode})")
        else:
            print(f"✅ {direction.upper()} EXEC @ {price} | Vol: {volume} | Conf: {probability:.2f}")

    def run(self):
        if not self.client.start():
            return

        print(f"🤖 RF Bot Started on {SYMBOL}... Press Ctrl+C to stop.")

        while True:
            try:
                # 1. Check Positions
                positions = mt5.positions_get(symbol=SYMBOL)
                if positions and len(positions) > 0:
                    print(f"Waiting... Position Open: {positions[0].ticket}")
                    time.sleep(60)
                    continue

                # 2. Get Data
                df = self.get_live_data()
                if df is not None:
                    # 3. Predict
                    input_data = self.prepare_input(df)
                    probs = self.model.predict_proba(input_data)[0]
                    prob_sell, prob_buy = probs[0], probs[1]
                    
                    print(f"🔮 {datetime.now().time().strftime('%H:%M')} | Buy: {prob_buy:.2f} | Sell: {prob_sell:.2f}")

                    # 4. Decision
                    if prob_buy > CONFIDENCE_THRESHOLD:
                        print("🚀 Signal: STRONG BUY")
                        self.execute_trade("buy", prob_buy)
                    elif prob_sell > CONFIDENCE_THRESHOLD:
                        print("🔻 Signal: STRONG SELL")
                        self.execute_trade("sell", prob_sell)
                    else:
                        print("... Holding (Signal Weak)")

                time.sleep(60)

            except KeyboardInterrupt:
                print("\n🛑 Bot Stopped.")
                break
            except Exception as e:
                print(f"⚠️ Error: {e}")
                time.sleep(10)

        self.client.shutdown()

if __name__ == "__main__":
    bot = AI_Trader_RF()
    bot.run()