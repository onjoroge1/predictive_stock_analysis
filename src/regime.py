"""
Market regime detection and event flags.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

def vol_bucket(atr_pct_14, q33, q66):
    """Classify volatility into low/med/high buckets."""
    if atr_pct_14 <= q33:
        return "low"
    elif atr_pct_14 >= q66:
        return "high"
    else:
        return "med"

def trend_bucket(slope, r2, th_r2=0.3):
    """Classify trend based on linear regression slope and R²."""
    if r2 < th_r2:
        return "chop"
    return "up" if slope > 0 else "down"

def regime_summary(atr_pct_14, slope50, r2_50, q33, q66):
    """Generate comprehensive regime summary."""
    vol_regime = vol_bucket(atr_pct_14, q33, q66)
    trend_regime = trend_bucket(slope50, r2_50)
    
    regime = {
        "vol": vol_regime,
        "trend": trend_regime, 
        "r2": r2_50,
        "atr_pct_14": atr_pct_14,
        "slope50": slope50
    }
    
    logger.info(f"Regime: {vol_regime} vol, {trend_regime} trend (R²={r2_50:.3f})")
    return regime

def earnings_window_flag(days_to_earnings):
    """Check if we're in earnings announcement window."""
    if days_to_earnings is None:
        return False
    return abs(days_to_earnings) <= 3

def gap_analysis(current_close, prev_close, threshold=0.02):
    """Analyze overnight gap for risk assessment."""
    if prev_close is None or prev_close == 0:
        return {"gap_pct": 0.0, "is_significant": False}
        
    gap_pct = (current_close - prev_close) / prev_close
    is_significant = abs(gap_pct) >= threshold
    
    return {
        "gap_pct": gap_pct,
        "is_significant": is_significant,
        "direction": "up" if gap_pct > 0 else "down"
    }

def market_stress_indicators(atr_pct_14, realized_vol_20, vwap_dev, 
                           vol_threshold=0.035, vwap_threshold=0.05):
    """Calculate market stress indicators."""
    stress_signals = []
    stress_score = 0.0
    
    # High volatility stress
    if atr_pct_14 > vol_threshold:
        stress_signals.append("high_volatility")
        stress_score += 0.3
    
    # Realized volatility spike
    if realized_vol_20 > vol_threshold:
        stress_signals.append("vol_spike") 
        stress_score += 0.2
        
    # VWAP deviation stress
    if abs(vwap_dev) > vwap_threshold:
        stress_signals.append("vwap_deviation")
        stress_score += 0.2
    
    # Normalize stress score to 0-1
    stress_score = min(1.0, stress_score)
    
    return {
        "stress_score": stress_score,
        "stress_signals": stress_signals,
        "is_stressed": stress_score > 0.4
    }

def regime_risk_adjustment(base_position_size, regime, stress_indicators):
    """Adjust position size based on regime and stress."""
    size_multiplier = 1.0
    
    # Volatility adjustments
    if regime["vol"] == "high":
        size_multiplier *= 0.6
    elif regime["vol"] == "low":
        size_multiplier *= 1.2
        
    # Trend adjustments  
    if regime["trend"] == "chop":
        size_multiplier *= 0.7
        
    # Stress adjustments
    if stress_indicators["is_stressed"]:
        size_multiplier *= (1.0 - 0.3 * stress_indicators["stress_score"])
    
    # Clamp to reasonable bounds
    size_multiplier = max(0.2, min(1.5, size_multiplier))
    
    adjusted_size = base_position_size * size_multiplier
    
    logger.info(f"Position size adjustment: {base_position_size:.2f} -> {adjusted_size:.2f} "
               f"(regime: {regime['vol']}/{regime['trend']}, stress: {stress_indicators['stress_score']:.2f})")
    
    return adjusted_size

if __name__ == "__main__":
    # Example usage
    regime = regime_summary(atr_pct_14=0.028, slope50=0.5, r2_50=0.65, q33=0.020, q66=0.040)
    stress = market_stress_indicators(0.028, 0.025, 0.03)
    adjusted_size = regime_risk_adjustment(1.0, regime, stress)
    print(f"Regime: {regime}, Stress: {stress}, Adjusted size: {adjusted_size}")