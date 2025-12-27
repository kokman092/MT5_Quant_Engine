import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# --- CONFIG ---
# Use the file you created in Step 3
DATA_PATH = "data/processed/EURUSD_training_data.csv" 
MODEL_PATH = "models/production/lstm_bot_v1.keras"

# Transaction cost (Spread). 0.00010 = 1 pip usually
SPREAD_COST = 0.00010 

def backtest():
    print("⏳ Loading Data & Model...")
    
    # 1. Load Data
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print("❌ Data file not found. Run 'run_pipeline.py' first.")
        return

    # 2. Load Model
    try:
        model = load_model(MODEL_PATH)
    except:
        print("❌ Model not found. Run 'train.py' first.")
        return

    print(f"📊 Data loaded: {len(df)} candles.")

    # 3. Prepare Data for LSTM
    # We need to reshape the data into windows of 60 candles
    # We will test on the LAST 500 candles (the most recent data)
    TEST_SIZE = 500
    if len(df) < TEST_SIZE + 60:
        print("❌ Not enough data to backtest.")
        return

    # Slice the data
    test_df = df.tail(TEST_SIZE).copy().reset_index(drop=True)
    
    # Select Features (MUST match training columns)
    feature_cols = ['open', 'high', 'low', 'close', 'tick_volume', 
                    'SMA_50', 'SMA_200', 'RSI', 'MACD', 'MACD_Signal']
    
    data_values = test_df[feature_cols].values
    close_prices = test_df['close'].values

    # Lists to track performance
    balance = 1000.0  # Start with $1000
    balance_history = [balance]
    position = None   # "buy", "sell", or None
    entry_price = 0.0
    wins = 0
    losses = 0

    print(f"\n🚀 Starting Backtest on last {TEST_SIZE} candles...")
    print("-" * 50)

    # Loop through the test data
    for i in range(60, len(test_df)):
        
        # A. Prepare Input
        window = data_values[i-60:i]
        ai_input = np.reshape(window, (1, 60, len(feature_cols)))

        # B. Predict
        prediction = model.predict(ai_input, verbose=0)[0][0]
        current_price = close_prices[i]

        # DEBUG: Print the "brain's" thought process
        # This helps us see if it's stuck at 0.5000
        # print(f"Candle {i} | Pred: {prediction:.5f}") 

        # C. Trading Logic (AGGRESSIVE MODE)
        
        # 1. Close Signal
        if position == "buy" and prediction < 0.50:
            profit = current_price - entry_price - SPREAD_COST
            balance += profit * 100000 
            position = None
            if profit > 0: wins += 1
            else: losses += 1
            print(f"📉 CLOSE BUY  | P/L: ${profit*100000:.2f} | Bal: ${balance:.2f}")

        elif position == "sell" and prediction > 0.50:
            profit = entry_price - current_price - SPREAD_COST
            balance += profit * 100000
            position = None
            if profit > 0: wins += 1
            else: losses += 1
            print(f"📈 CLOSE SELL | P/L: ${profit*100000:.2f} | Bal: ${balance:.2f}")

        # 2. Open Signal (Threshold lowered to 0.50 to FORCE trades)
        if position is None:
            if prediction > 0.50: # Was 0.60
                position = "buy"
                entry_price = current_price
                print(f"🟢 OPEN BUY   @ {current_price:.5f} | Conf: {prediction:.4f}")
            elif prediction < 0.50: # Was 0.40
                position = "sell"
                entry_price = current_price
                print(f"🔴 OPEN SELL  @ {current_price:.5f} | Conf: {prediction:.4f}")

        # Update balance
        balance_history.append(balance)
    # --- RESULTS ---
    print("-" * 50)
    print(f"🏁 Final Balance: ${balance:.2f}")
    print(f"✅ Wins: {wins} | ❌ Losses: {losses}")
    if wins + losses > 0:
        print(f"🎯 Win Rate: {(wins / (wins + losses)) * 100:.2f}%")
    else:
        print("⚠️ No trades taken (Signals were too weak).")

    # Optional: Plot the balance curve
    plt.plot(balance_history)
    plt.title("AI Bot Account Balance Simulation")
    plt.xlabel("Candles")
    plt.ylabel("Balance ($)")
    plt.show()

if __name__ == "__main__":
    backtest()