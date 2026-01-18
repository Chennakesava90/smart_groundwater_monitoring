"""
Random Forest Regressor training module
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
from utils.preprocessing import prepare_features


def train_random_forest(df, test_size=0.2, random_state=42):
    """
    Train Random Forest Regressor model
    
    Args:
        df: DataFrame with features and target
        test_size: Proportion of data for testing
        random_state: Random seed
    
    Returns:
        model: Trained RandomForestRegressor
        scaler: Fitted StandardScaler
        X_test: Test features
        y_test: Test target
        y_pred: Predictions on test set
    """
    # Prepare features
    X, y, feature_names = prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    
    # Save model and scaler
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/rf_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    
    return model, scaler, X_test, y_test, y_pred, feature_names
