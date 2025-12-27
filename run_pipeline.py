from src.connectors.mt5_client import MT5Client
from src.data_pipeline.ingestion import DataIngestion
from src.data_pipeline.features import FeatureEngineer
from src.data_pipeline.preprocessing import DataPreprocessor
import MetaTrader5 as mt5

def main():
    # 1. Connect
    client = MT5Client()
    if not client.start():
        return

    # 2. Fetch Raw Data
    ingestor = DataIngestion(client)
    
    # FIX: Add the dot at the end!
    SYMBOL_NAME = "BTCUSD." 
    
    # Fetch 20,000 candles for training
    df = ingestor.fetch_data(SYMBOL_NAME, mt5.TIMEFRAME_H1, n_candles=90000)
    
    if df is not None:
        ingestor.save_to_csv(df, SYMBOL_NAME)
    else:
        print(f"❌ Failed to fetch data for {SYMBOL_NAME}")
        return

    # ... rest of the code ...

    # 3. Add Features (Indicators)
    engineer = FeatureEngineer()
    df_with_features = engineer.add_indicators(df)

    # 4. Normalize Data (Prepare for AI)
    preprocessor = DataPreprocessor()
    
    # UPDATE THIS LIST:
    cols_to_scale = [
        'open', 'high', 'low', 'close', 'tick_volume', 
        'SMA_50', 'RSI', 'Log_Returns', 'Volatility',
        'Return_Lag1', 'Return_Lag2', 'Return_Lag3',
        'Hour', 'DayOfWeek'
    ]
    
    df_ready = preprocessor.scale_data(df_with_features, cols_to_scale)
    
    # ... save to csv ...

    # 5. Save Final Dataset
    df_ready.to_csv("data/processed/EURUSD_training_data.csv", index=False)
    print("🚀 Pipeline complete! Training data ready in data/processed/")

    client.shutdown()

if __name__ == "__main__":
    main()