#!/usr/bin/env python3
"""
LLM utilities for safe payload building and response parsing.
"""

def safe_float(value, default=None):
    """Safely convert value to float, handling None and string 'None'."""
    if value in (None, '', 'None', 'null'):
        return default
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def safe_int(value, default=None):
    """Safely convert value to int, handling None and string 'None'."""
    if value in (None, '', 'None', 'null'):
        return default
    if isinstance(value, (int, float)):
        return int(value)
    try:
        return int(value)
    except (ValueError, TypeError):
        return default

def safe_str(value, default=''):
    """Safely convert value to string, handling None."""
    if value is None:
        return default
    return str(value)

def build_llm_payload(model_data, symbol, asof_date):
    """Build safe LLM payload with proper type handling."""
    try:
        # Extract predictions safely
        predictions = model_data.get('predictions', {})
        uncertainty = model_data.get('uncertainty', {})
        
        # Build safe payload
        payload = {
            "SYMBOL": symbol,
            "ASOF_DATE": asof_date,
            "LAST_CLOSE": safe_float(model_data.get('close'), 0.0),
            "ATR_PCT_14": safe_float(model_data.get('atr_pct_14'), 2.0),
            "RSI_14": safe_float(model_data.get('rsi_14'), 50.0),
            "MACD_SIGNAL": safe_float(model_data.get('macd_signal'), 0.0),
            "BB_POSITION": safe_float(model_data.get('bb_position'), 0.5),
            "VOLUME_RATIO": safe_float(model_data.get('volume_ratio'), 1.0),
            "VOLATILITY_20D": safe_float(model_data.get('volatility_20d'), 0.02),
            "P_UP_H5": safe_float(predictions.get('h5', {}).get('probability'), 0.5),
            "P_UP_H10": safe_float(predictions.get('h10', {}).get('probability'), 0.5),
            "P_UP_H20": safe_float(predictions.get('h20', {}).get('probability'), 0.5),
            "Y_ENS_H5": safe_float(predictions.get('h5', {}).get('return'), 0.0),
            "Y_ENS_H10": safe_float(predictions.get('h10', {}).get('return'), 0.0),
            "Y_ENS_H20": safe_float(predictions.get('h20', {}).get('return'), 0.0),
            "BANDW_NORM_H5": safe_float(uncertainty.get('bandw_norm_h5'), 1.0),
            "BANDW_NORM_H10": safe_float(uncertainty.get('bandw_norm_h10'), 1.0),
            "BANDW_NORM_H20": safe_float(uncertainty.get('bandw_norm_h20'), 1.0),
            "COVERAGE_H5": safe_float(uncertainty.get('coverage_h5'), 0.75),
            "COVERAGE_H10": safe_float(uncertainty.get('coverage_h10'), 0.75),
            "COVERAGE_H20": safe_float(uncertainty.get('coverage_h20'), 0.75),
        }
        
        return payload
        
    except Exception as e:
        print(f"Error building LLM payload: {e}")
        # Return minimal safe payload
        return {
            "SYMBOL": symbol,
            "ASOF_DATE": asof_date,
            "LAST_CLOSE": 0.0,
            "P_UP_H5": 0.5,
            "P_UP_H10": 0.5,
            "P_UP_H20": 0.5,
            "BANDW_NORM_H5": 1.0,
            "BANDW_NORM_H10": 1.0,
            "BANDW_NORM_H20": 1.0,
        }

def parse_llm_response(response_text):
    """Parse LLM response safely."""
    try:
        import json
        import re
        
        # Try to extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            response_data = json.loads(json_match.group())
        else:
            # Fallback parsing
            response_data = {}
        
        # Safely extract fields
        result = {
            "action": safe_str(response_data.get("action", "PASS")),
            "direction": safe_str(response_data.get("direction", "PASS")),
            "confidence": safe_float(response_data.get("confidence"), 0.0),
            "size": safe_float(response_data.get("size"), 0.0),
            "entry_price": safe_float(response_data.get("entry_price"), 0.0),
            "stop_loss": safe_float(response_data.get("stop_loss"), 0.0),
            "take_profit": safe_float(response_data.get("take_profit"), 0.0),
            "reasoning": safe_str(response_data.get("reasoning", "No reasoning provided")),
            "risk_level": safe_str(response_data.get("risk_level", "MEDIUM")),
        }
        
        # Normalize action to direction
        if result["action"] in ["BUY", "SELL"]:
            result["direction"] = result["action"]
        elif result["action"] == "PASS":
            result["direction"] = "PASS"
        
        return result
        
    except Exception as e:
        print(f"Error parsing LLM response: {e}")
        # Return safe fallback
        return {
            "action": "PASS",
            "direction": "PASS", 
            "confidence": 0.0,
            "size": 0.0,
            "entry_price": 0.0,
            "stop_loss": 0.0,
            "take_profit": 0.0,
            "reasoning": f"LLM parsing failed: {str(e)}",
            "risk_level": "HIGH",
        }
