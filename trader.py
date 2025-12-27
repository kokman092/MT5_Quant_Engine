import MetaTrader5 as mt5
import pandas as pd
import time
from datetime import datetime

from src.config import Config
from src.connectors.mt5_client import MT5Client
from src.data_pipeline.features import FeatureEngineer
from src.strategies.lstm_strategy import LSTMStrategy
from src.execution.executor import Executor

class AI_Trader:
    def __init__(self):
        # Initialize connection
        self.client = MT5Client()
        self.feature_engine = FeatureEngineer()
        
        # Initialize Strategy and Executor
        self.strategy = LSTMStrategy()
        self.executor = Executor()
        
    def get_live_data(self):
        """Fetches the last 500 candles to ensure indicators have enough data."""
        rates = mt5.copy_rates_from_pos(Config.SYMBOL, Config.TIMEFRAME, 0, 500)
        
        if rates is None:
            print("❌ Failed to fetch live data")
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        
        # Add Indicators
        df = self.feature_engine.add_indicators(df)
        
        # Safety Check
        if len(df) == 0:
            print("⚠️ Dataframe empty after adding indicators. Fetch size might be too small.")
            return None

        # Scaling is now handled inside the Strategy
        return df

    def run(self):
        """The Main Infinite Loop"""
        if not self.client.start():
            return

        print(f"🤖 AI Bot Started on {Config.SYMBOL} ({Config.TIMEFRAME})... Press Ctrl+C to stop.")

        while True:
            try:
                # 1. Check if we already have an open position
                positions = mt5.positions_get(symbol=Config.SYMBOL)
                if positions and len(positions) > 0:
                    print(f"Waiting... Position already open: Ticket {positions[0].ticket}")
                    time.sleep(60) # Wait 1 minute
                    continue

                # 2. Get Data
                df = self.get_live_data()
                
                if df is not None:
                    # 3. Analyze & Predict
                    signal, confidence = self.strategy.analyze(df)
                    
                    if signal != "hold":
                        print(f"🔮 {datetime.now().time().strftime('%H:%M:%S')} | Prediction: {confidence:.4f}")
                        print(f"🚀 Signal: STRONG {signal.upper()}")
                        self.executor.execute_trade(signal)
                    else:
                        print(f"🔮 {datetime.now().time().strftime('%H:%M:%S')} | Prediction: {confidence:.4f} (Hold)")

                # Wait for next check
                print("💤 Sleeping for 1 minute...")
                time.sleep(60)

            except KeyboardInterrupt:
                print("\n🛑 Bot Stopped by User")
                break
            except Exception as e:
                print(f"⚠️ Unexpected Error: {e}")
                time.sleep(10)

        self.client.shutdown()

if __name__ == "__main__":
    bot = AI_Trader()
    bot.run()
