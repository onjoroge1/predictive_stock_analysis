"""
Ensemble methods for blending TCN + LGBM + baseline predictions.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

def perf_weights(mae: dict[str, float], eps=1e-6):
    """Calculate performance-based weights from MAE scores."""
    inv = {k: 1/(v + eps) for k, v in mae.items()}
    s = sum(inv.values())
    return {k: v/s for k, v in inv.items()}

def blend_returns(preds: dict[str, float], maes: dict[str, float]) -> float:
    """Blend return predictions using performance-based weights."""
    try:
        w = perf_weights(maes)
        blended = sum(w[k] * preds[k] for k in preds if k in w)
        logger.info(f"Ensemble blend: {blended:.4f} from {preds} with weights {w}")
        return blended
    except Exception as e:
        logger.error(f"Ensemble blending failed: {e}")
        return preds.get('lgbm', 0.0)  # fallback to LGBM

def cond_mean_from_lgbm(p_up: float, m_up: float, m_dn: float) -> float:
    """Expected return under two-point model from LightGBM probabilities."""
    return p_up * m_up + (1 - p_up) * m_dn

def robust_ensemble(preds: dict[str, float], maes: dict[str, float], 
                   fallback_strategy='median') -> float:
    """Robust ensemble with fallback strategies."""
    try:
        # Primary: performance-weighted blend
        return blend_returns(preds, maes)
    except:
        # Fallback strategies
        if fallback_strategy == 'median':
            return np.median(list(preds.values()))
        elif fallback_strategy == 'mean':
            return np.mean(list(preds.values()))
        else:
            return preds.get('lgbm', 0.0)

def ensemble_confidence(preds: dict[str, float], maes: dict[str, float]) -> float:
    """Calculate ensemble confidence based on prediction agreement."""
    try:
        weights = perf_weights(maes)
        values = list(preds.values())
        
        # Agreement measure: inverse of weighted standard deviation
        if len(values) <= 1:
            return 0.5
            
        weighted_mean = blend_returns(preds, maes)
        weighted_var = sum(w * (preds[k] - weighted_mean)**2 
                          for k, w in weights.items() if k in preds)
        
        # Convert variance to confidence (0-1 scale)
        confidence = 1.0 / (1.0 + 10 * weighted_var)
        return max(0.0, min(1.0, confidence))
        
    except Exception as e:
        logger.error(f"Confidence calculation failed: {e}")
        return 0.5

if __name__ == "__main__":
    # Example usage
    preds = {"tcn": 0.012, "slope": 0.008, "flat": 0.0, "lgbm": 0.015}
    maes = {"tcn": 0.025, "slope": 0.032, "flat": 0.028, "lgbm": 0.021}
    
    blended = blend_returns(preds, maes)
    confidence = ensemble_confidence(preds, maes)
    print(f"Ensemble: {blended:.4f} (confidence: {confidence:.3f})")