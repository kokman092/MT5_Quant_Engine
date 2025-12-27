import os
import MetaTrader5 as mt5
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    # MT5 Connection
    MT5_LOGIN = int(os.getenv("MT5_LOGIN", 0))
    MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
    MT5_SERVER = os.getenv("MT5_SERVER", "")
    MT5_PATH = os.getenv("MT5_PATH", "")

    # Trading Settings
    SYMBOL = "BTCUSD.m"  # Consider moving to .env or making configurable
    TIMEFRAME = mt5.TIMEFRAME_H1
    VOLUME = 0.01
    DEVIATION = 20
    MAGIC_NUMBER = 999
    
    # Model Paths
    MODEL_PATH = "models/production/lstm_bot_v1.keras"
    SCALER_PATH = "models/scaler.pkl"
    
    # Strategy Settings
    ENABLE_TRADING = True
