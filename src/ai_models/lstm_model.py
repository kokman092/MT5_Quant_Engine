import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

class LSTMModel:
    def __init__(self, input_shape):
        """
        :param input_shape: Tuple (time_steps, number_of_features)
        """
        self.input_shape = input_shape

    def build_model(self):
        model = Sequential()

        # Layer 1: LSTM
        # return_sequences=True is needed if stacking multiple LSTM layers
        model.add(Input(shape=self.input_shape))
        model.add(LSTM(units=50, return_sequences=True))
        model.add(Dropout(0.2)) # Randomly drop 20% of neurons to prevent overfitting

        # Layer 2: LSTM
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dropout(0.2))

        # Layer 3: Dense (The Decision Layer)
        # Sigmoid activation outputs a probability between 0 and 1
        model.add(Dense(units=1, activation='sigmoid'))

        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        return model