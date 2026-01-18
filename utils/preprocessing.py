"""
Data preprocessing utilities for groundwater monitoring dataset
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import json


def load_latest_dataset(upload_folder="dataset/uploads"):
    """Load the latest uploaded CSV file"""
    if not os.path.exists(upload_folder):
        return None
    
    files = [f for f in os.listdir(upload_folder) if f.endswith('.csv')]
    if not files:
        return None
    
    # Get the most recently modified file
    files_with_time = [(f, os.path.getmtime(os.path.join(upload_folder, f))) for f in files]
    latest_file = max(files_with_time, key=lambda x: x[1])[0]
    
    file_path = os.path.join(upload_folder, latest_file)
    df = pd.read_csv(file_path)
    
    return df, file_path


def prepare_features(df):
    """
    Prepare features for model training
    Returns: X (features), y (target), feature_names
    """
    # Expected columns
    feature_cols = ['rainfall', 'soil_moisture', 'temperature', 'humidity']
    target_col = 'groundwater_level'
    
    # Check if target exists
    if target_col not in df.columns:
        # Try to find similar column names
        possible_targets = [col for col in df.columns if 'groundwater' in col.lower() or 'level' in col.lower()]
        if possible_targets:
            target_col = possible_targets[0]
        else:
            raise ValueError("Target column 'groundwater_level' not found in dataset")
    
    # Check and map feature columns
    available_features = []
    for col in feature_cols:
        if col in df.columns:
            available_features.append(col)
        else:
            # Try to find similar column names
            possible_cols = [c for c in df.columns if col.split('_')[0] in c.lower()]
            if possible_cols:
                available_features.append(possible_cols[0])
    
    if len(available_features) < 2:
        raise ValueError(f"Insufficient features found. Need at least 2, found: {available_features}")
    
    # Select features and target
    X = df[available_features].copy()
    y = df[target_col].copy()
    
    # Handle missing values
    X = X.fillna(X.mean())
    y = y.fillna(y.mean())
    
    return X, y, available_features


def prepare_lstm_data(df, sequence_length=10):
    """
    Prepare data for LSTM model (time-series)
    Returns: X_seq, y_seq
    """
    target_col = 'groundwater_level'
    
    # Check if target exists
    if target_col not in df.columns:
        possible_targets = [col for col in df.columns if 'groundwater' in col.lower() or 'level' in col.lower()]
        if possible_targets:
            target_col = possible_targets[0]
        else:
            raise ValueError("Target column 'groundwater_level' not found in dataset")
    
    # Check if date column exists for sorting
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
    if date_cols:
        try:
            df = df.sort_values(by=date_cols[0])
        except:
            pass
    
    # Use all numeric columns for LSTM
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Ensure target is included
    if target_col not in numeric_cols:
        # If target is not numeric, add it
        if target_col in df.columns:
            numeric_cols.append(target_col)
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
    
    # Prepare values with all numeric columns (including target)
    values = df[numeric_cols].fillna(df[numeric_cols].mean()).values
    
    # Extract target column index
    target_idx = numeric_cols.index(target_col) if target_col in numeric_cols else -1
    
    # Create sequences
    X_seq = []
    y_seq = []
    
    for i in range(len(values) - sequence_length):
        X_seq.append(values[i:i+sequence_length])
        # Extract target from the last column or specified index
        if values.ndim > 1:
            if target_idx >= 0:
                y_seq.append(values[i+sequence_length, target_idx])
            else:
                y_seq.append(values[i+sequence_length, -1])
        else:
            y_seq.append(values[i+sequence_length])
    
    return np.array(X_seq), np.array(y_seq)


def save_metadata(metadata, filepath="models/metadata.json"):
    """Save metadata to JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=4)


def load_metadata(filepath="models/metadata.json"):
    """Load metadata from JSON file"""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None
