"""
Model evaluation metrics
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os


def calculate_metrics(y_true, y_pred):
    """
    Calculate MAE, RMSE, and R² score
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        dict with mae, rmse, r2
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2)
    }


def save_metrics(rf_metrics, lstm_metrics, filepath="models/metrics.json"):
    """Save model metrics to JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    metrics = {
        'rf': rf_metrics,
        'lstm': lstm_metrics
    }
    
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)


def load_metrics(filepath="models/metrics.json"):
    """Load metrics from JSON file"""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None


def select_best_model(metrics):
    """
    Select best model based on lowest RMSE (tie-breaker: highest R²)
    
    Args:
        metrics: dict with 'rf' and 'lstm' keys, each containing metrics
    
    Returns:
        'rf' or 'lstm'
    """
    rf_rmse = metrics['rf']['rmse']
    lstm_rmse = metrics['lstm']['rmse']
    
    rf_r2 = metrics['rf']['r2']
    lstm_r2 = metrics['lstm']['r2']
    
    if rf_rmse < lstm_rmse:
        return 'rf'
    elif lstm_rmse < rf_rmse:
        return 'lstm'
    else:
        # Tie-breaker: highest R²
        return 'rf' if rf_r2 >= lstm_r2 else 'lstm'
