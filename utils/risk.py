"""
Risk classification utilities
"""
import numpy as np


def get_risk_reason(predicted_level, rainfall=None, soil_moisture=None, temperature=None, humidity=None, 
                    safe_threshold=60, moderate_threshold=40):
    """
    Get risk classification and detailed explanation based on predicted level and features
    
    Args:
        predicted_level: Predicted groundwater level
        rainfall: Rainfall value (optional)
        soil_moisture: Soil moisture value (optional)
        temperature: Temperature value (optional)
        humidity: Humidity value (optional)
        safe_threshold: Threshold for safe (>= this value)
        moderate_threshold: Threshold for moderate (between moderate and safe)
    
    Returns:
        dict with 'risk_label', 'reason_text', 'meaning', 'suggestions'
    """
    # Classify risk
    if predicted_level >= safe_threshold:
        risk_label = 'Safe'
        meaning = 'Groundwater level is normal and stable'
        
        reasons = []
        if rainfall is not None and rainfall > 10:
            reasons.append('rainfall is good')
        if soil_moisture is not None and soil_moisture > 50:
            reasons.append('soil moisture is adequate')
        if temperature is not None and temperature < 30:
            reasons.append('temperature is moderate')
        if humidity is not None and humidity > 60:
            reasons.append('humidity levels are favorable')
        
        if not reasons:
            reasons.append('groundwater level is stable and above safe threshold')
        
        reason_text = f"Groundwater level ({predicted_level:.2f}) is above safe threshold. " + \
                     f"Conditions are favorable: {', '.join(reasons)}."
        suggestions = "Continue monitoring. Maintain current water management practices."
        
    elif predicted_level >= moderate_threshold:
        risk_label = 'Moderate'
        meaning = 'Warning zone - groundwater level is decreasing'
        
        reasons = []
        if predicted_level < safe_threshold:
            reasons.append('groundwater level is below optimal range')
        if rainfall is not None and rainfall < 10:
            reasons.append('rainfall is low')
        elif rainfall is not None:
            reasons.append('rainfall is moderate')
        if soil_moisture is not None and soil_moisture < 50:
            reasons.append('soil moisture is decreasing')
        elif soil_moisture is not None:
            reasons.append('soil moisture is moderate')
        if temperature is not None and temperature > 30:
            reasons.append('temperature is elevated')
        if humidity is not None and humidity < 60:
            reasons.append('humidity is below optimal')
        
        if not reasons:
            reasons.append('groundwater level is in moderate range')
        
        reason_text = f"Groundwater level ({predicted_level:.2f}) is in moderate range. " + \
                     f"Warning indicators: {', '.join(reasons)}."
        suggestions = "Monitor regularly. Prepare mitigation measures. Consider water conservation strategies."
        
    else:
        risk_label = 'Critical'
        meaning = 'High drought/fire risk - immediate action required'
        
        reasons = []
        reasons.append('groundwater level is very low')
        if rainfall is not None and rainfall < 5:
            reasons.append('rainfall is critically low')
        elif rainfall is not None:
            reasons.append('rainfall is insufficient')
        if soil_moisture is not None and soil_moisture < 40:
            reasons.append('soil moisture is critically low')
        elif soil_moisture is not None:
            reasons.append('soil moisture is below optimal')
        if temperature is not None and temperature > 35:
            reasons.append('temperature is very high')
        elif temperature is not None and temperature > 30:
            reasons.append('temperature is elevated')
        if humidity is not None and humidity < 50:
            reasons.append('humidity is very low')
        
        reason_text = f"Groundwater level ({predicted_level:.2f}) is critically low. " + \
                     f"Critical factors: {', '.join(reasons)}."
        suggestions = "Increase water retention measures. Implement irrigation planning. Activate fire prevention protocols. Immediate action required."
    
    return {
        'risk_label': risk_label,
        'meaning': meaning,
        'reason_text': reason_text,
        'suggestions': suggestions
    }


def classify_risk(groundwater_level, safe_threshold=60, moderate_threshold=40):
    """
    Classify risk based on groundwater level
    
    Args:
        groundwater_level: Groundwater level value
        safe_threshold: Threshold for safe (>= this value)
        moderate_threshold: Threshold for moderate (between moderate and safe)
    
    Returns:
        'safe', 'moderate', or 'critical'
    """
    if groundwater_level >= safe_threshold:
        return 'safe'
    elif groundwater_level >= moderate_threshold:
        return 'moderate'
    else:
        return 'critical'


def calculate_risk_distribution(predictions, safe_threshold=60, moderate_threshold=40):
    """
    Calculate risk distribution from predictions
    
    Args:
        predictions: Array of predicted groundwater levels
        safe_threshold: Threshold for safe
        moderate_threshold: Threshold for moderate
    
    Returns:
        dict with counts for safe, moderate, critical
    """
    safe_count = 0
    moderate_count = 0
    critical_count = 0
    
    for pred in predictions:
        risk = classify_risk(pred, safe_threshold, moderate_threshold)
        if risk == 'safe':
            safe_count += 1
        elif risk == 'moderate':
            moderate_count += 1
        else:
            critical_count += 1
    
    total = len(predictions)
    
    return {
        'safe': safe_count,
        'moderate': moderate_count,
        'critical': critical_count,
        'safe_pct': (safe_count / total * 100) if total > 0 else 0,
        'moderate_pct': (moderate_count / total * 100) if total > 0 else 0,
        'critical_pct': (critical_count / total * 100) if total > 0 else 0
    }
