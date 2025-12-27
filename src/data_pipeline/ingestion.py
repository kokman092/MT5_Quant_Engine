import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime
import pytz

class DataIngestion:
    def __init__(self, mt5_client):
        self.client = mt5_client

    def fetch_data(self, symbol, timeframe, n_candles=1000):
        """
        Fetches OHLC data from MT5.
        
        :param symbol: e.g., "EURUSD"
        :param timeframe: mt5.TIMEFRAME_M5, mt5.TIMEFRAME_H1, etc.
        :param n_candles: Number of candles to fetch
        """
        # Ensure connection exists
        if not mt5.terminal_info():
            print("MT5 not connected, attempting to reconnect...")
            self.client.start()

        # Set timezone to UTC to avoid confusion
        timezone = pytz.timezone("Etc/UTC")
        utc_from = datetime.now(timezone)

        # Copy rates
        rates = mt5.copy_rates_from(symbol, timeframe, utc_from, n_candles)

        if rates is None or len(rates) == 0:
            print(f"❌ No data found for {symbol}")
            return None

        # Convert to DataFrame
        df = pd.DataFrame(rates)
        
        # Convert time in seconds to datetime format
        df['time'] = pd.to_datetime(df['time'], unit='s')
        
        # Drop columns we don't need for AI usually (spread, real_volume)
        # We keep tick_volume as it is often useful
        df = df[['time', 'open', 'high', 'low', 'close', 'tick_volume']]
        
        print(f"✅ Fetched {len(df)} rows for {symbol}")
        return df

    def save_to_csv(self, df, symbol):
        """Saves raw data to the data/raw folder."""
        filename = f"data/raw/{symbol}_raw.csv"
        df.to_csv(filename, index=False)
        print(f"💾 Data saved to {filename}")