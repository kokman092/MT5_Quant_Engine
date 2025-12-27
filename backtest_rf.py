import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --- CONFIG ---
DATA_PATH = "data/processed/EURUSD_training_data.csv"
MODEL_PATH = "models/production/rf_bot_v1.pkl"
SPREAD_COST = 0.00010  # 1 Pip spread

# FILTER: Only take trades where the model is X% confident
CONFIDENCE_THRESHOLD = 0.52  # Try 0.52, 0.55, 0.60

def backtest():
    print("⏳ Loading Data & Model...")
    
    # 1. Load Data
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print("❌ Data file not found.")
        return

    # 2. Load Random Forest Model
    try:
        model = joblib.load(MODEL_PATH)
    except:
        print("❌ Model not found.")
        return

    print(f"📊 Data loaded: {len(df)} candles.")

    # 3. Setup Features (MUST MATCH train_rf.py EXACTLY)
    feature_cols = [
        'open', 'high', 'low', 'close', 'tick_volume', 
        'SMA_50', 'RSI', 'Log_Returns', 'Volatility',
        'Return_Lag1', 'Return_Lag2', 'Return_Lag3',
        'Hour', 'DayOfWeek'
    ]
    
    # Use the last 1000 candles for testing
    TEST_SIZE = 1000
    test_df = df.tail(TEST_SIZE).copy().reset_index(drop=True)
    
    # Prepare X (Features) and Close Prices for simulation
    X_test = test_df[feature_cols]
    close_prices = test_df['close'].values
    
    # Run predictions on the WHOLE batch at once (Much faster for RF)
    # proba returns [[prob_down, prob_up], [prob_down, prob_up]...]
    all_probs = model.predict_proba(X_test)

    # Simulation Variables
    balance = 1000.0
    balance_history = [balance]
    position = None # "buy", "sell", None
    entry_price = 0.0
    wins = 0
    losses = 0

    print(f"\n🚀 Starting Backtest (Threshold: {CONFIDENCE_THRESHOLD*100}%)")
    print("-" * 50)

    for i in range(len(test_df)):
        current_price = close_prices[i]
        
        # Prob of UP (Buy) is index 1, Prob of DOWN (Sell) is index 0
        prob_sell = all_probs[i][0]
        prob_buy = all_probs[i][1]
        
        # --- TRADING LOGIC ---

        # 1. Check Exit
        if position == "buy":
            # Exit if signal weakens significantly (below 50%)
            if prob_buy < 0.50:
                profit = current_price - entry_price - SPREAD_COST
                balance += profit * 100000 
                position = None
                if profit > 0: wins += 1
                else: losses += 1
                # print(f"📉 CLOSE BUY | Bal: ${balance:.2f}")

        elif position == "sell":
            if prob_sell < 0.50:
                profit = entry_price - current_price - SPREAD_COST
                balance += profit * 100000
                position = None
                if profit > 0: wins += 1
                else: losses += 1
                # print(f"📈 CLOSE SELL | Bal: ${balance:.2f}")

        # 2. Check Entry (Only if Confident)
        if position is None:
            if prob_buy > CONFIDENCE_THRESHOLD:
                position = "buy"
                entry_price = current_price
                print(f"🟢 OPEN BUY  @ {current_price:.5f} | Conf: {prob_buy:.2f}")
            elif prob_sell > CONFIDENCE_THRESHOLD:
                position = "sell"
                entry_price = current_price
                print(f"🔴 OPEN SELL @ {current_price:.5f} | Conf: {prob_sell:.2f}")

        balance_history.append(balance)

    # --- RESULTS ---
    print("-" * 50)
    print(f"🏁 Final Balance: ${balance:.2f}")
    total_trades = wins + losses
    if total_trades > 0:
        win_rate = (wins / total_trades) * 100
        print(f"📊 Trades: {total_trades} | Wins: {wins} | Losses: {losses}")
        print(f"🎯 Win Rate: {win_rate:.2f}%")
    else:
        print("⚠️ No trades taken. Try lowering CONFIDENCE_THRESHOLD.")

    plt.plot(balance_history)
    plt.title(f"RF Bot Balance (Thresh: {CONFIDENCE_THRESHOLD})")
    plt.show()

if __name__ == "__main__":
    backtest()