"""
LSTM model training module
"""
import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
import os
from utils.preprocessing import prepare_lstm_data


def train_lstm(df, sequence_length=10, epochs=50, batch_size=32, test_size=0.2):
    """
    Train LSTM model for time-series prediction
    
    Args:
        df: DataFrame with time-series data
        sequence_length: Length of input sequences
        epochs: Number of training epochs
        batch_size: Batch size for training
        test_size: Proportion of data for testing
    
    Returns:
        model: Trained LSTM model
        scaler: Fitted MinMaxScaler
        X_test: Test sequences
        y_test: Test targets
        y_pred: Predictions on test set
    """
    # Prepare LSTM data
    X_seq, y_seq = prepare_lstm_data(df, sequence_length=sequence_length)
    
    if len(X_seq) == 0:
        raise ValueError("Insufficient data for LSTM training. Need at least sequence_length + 1 samples.")
    
    # Reshape if needed (LSTM expects 3D: samples, timesteps, features)
    if X_seq.ndim == 2:
        X_seq = X_seq.reshape((X_seq.shape[0], X_seq.shape[1], 1))
    
    # Split data
    split_idx = int(len(X_seq) * (1 - test_size))
    X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
    
    # Scale data
    scaler = MinMaxScaler()
    
    # Flatten for scaling
    X_train_flat = X_train.reshape(-1, X_train.shape[-1])
    X_test_flat = X_test.reshape(-1, X_test.shape[-1])
    
    X_train_scaled = scaler.fit_transform(X_train_flat)
    X_test_scaled = scaler.transform(X_test_flat)
    
    # Reshape back
    X_train_scaled = X_train_scaled.reshape(X_train.shape)
    X_test_scaled = X_test_scaled.reshape(X_test.shape)
    
    # Scale target
    y_scaler = MinMaxScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).flatten()
    
    # Build LSTM model
    model = Sequential([
        LSTM(50, activation='relu', return_sequences=True, input_shape=(X_train_scaled.shape[1], X_train_scaled.shape[2])),
        Dropout(0.2),
        LSTM(50, activation='relu', return_sequences=False),
        Dropout(0.2),
        Dense(25, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    
    # Train model
    model.fit(
        X_train_scaled, y_train_scaled,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0
    )
    
    # Make predictions
    y_pred_scaled = model.predict(X_test_scaled, verbose=0)
    y_pred = y_scaler.inverse_transform(y_pred_scaled).flatten()
    y_test_actual = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    
    # Save model
    os.makedirs("models", exist_ok=True)
    model.save("models/lstm_model.h5")
    
    # Save scalers
    import joblib
    joblib.dump(scaler, "models/lstm_scaler.pkl")
    joblib.dump(y_scaler, "models/lstm_y_scaler.pkl")
    
    return model, scaler, y_scaler, X_test, y_test_actual, y_pred
