import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib # To save the scaler for later use

class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def scale_data(self, df, features_to_scale):
        """
        Scales the selected columns to 0-1 range.
        Saves the scaler logic so we can reverse it later or use it on live data.
        """
        df_scaled = df.copy()
        
        # Fit and transform the data
        scaled_values = self.scaler.fit_transform(df_scaled[features_to_scale])
        
        # Create a new DF with scaled values
        df_scaled[features_to_scale] = scaled_values
        
        # Save the scaler (Critical for live trading!)
        joblib.dump(self.scaler, 'models/scaler.pkl')
        print("✅ Data scaled and Scaler saved to models/scaler.pkl")
        
        return df_scaled