import pandas as pd
import numpy as np
import os
from src.ai_models.lstm_model import LSTMModel
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
DATA_PATH = "data/processed/EURUSD_training_data.csv"
MODEL_SAVE_PATH = "models/production/lstm_bot_v1.keras"
TIME_STEPS = 60  # Look back at 60 candles to predict the next one

def create_sequences(data, time_steps):
    """
    Converts a 2D dataset into a 3D dataset for LSTM.
    Input Shape: (Total_Rows, Features)
    Output Shape: (Samples, Time_Steps, Features)
    """
    X, y = [], []
    # We exclude the 'time' column and 'Target' column from features
    # Assuming 'Target' is the last column and 'time' is the first
    feature_cols = data.columns.drop(['time', 'Target'])
    data_values = data[feature_cols].values
    target_values = data['Target'].values

    for i in range(len(data_values) - time_steps):
        X.append(data_values[i:(i + time_steps)])
        y.append(target_values[i + time_steps])
        
    return np.array(X), np.array(y)

def main():
    # 1. Load Data
    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: Data file not found at {DATA_PATH}. Run pipeline first.")
        return

    df = pd.read_csv(DATA_PATH)
    print(f"📊 Loaded data shape: {df.shape}")

    # 2. Prepare Sequences for LSTM
    print("🔄 Preparing data sequences (this might take a moment)...")
    X, y = create_sequences(df, TIME_STEPS)
    
    # Check if we have enough data
    if len(X) == 0:
        print("❌ Not enough data to create sequences. Increase your fetch size.")
        return

    print(f"✅ Data ready. X shape: {X.shape}, y shape: {y.shape}")

    # 3. Split into Train/Test
    # Shuffle=False is CRITICAL for time-series. We train on the past, test on the "future".
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # 4. Build Model
    # X.shape[1] is TIME_STEPS, X.shape[2] is number of features
    model_builder = LSTMModel(input_shape=(X.shape[1], X.shape[2]))
    model = model_builder.build_model()
    
    print("\n🧠 Model Architecture:")
    model.summary()

    # 5. Train Model
    print("\n🏋️ Starting training...")
    history = model.fit(
        X_train, y_train,
        epochs=50,            # How many times to loop through the data
        batch_size=64,        # How many samples to process at once
        validation_data=(X_test, y_test),
        verbose=1
    )

    # 6. Save Model
    # Ensure directory exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"\n💾 Model saved successfully to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()