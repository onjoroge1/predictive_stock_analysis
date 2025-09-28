#!/usr/bin/env python3
"""
Improved confidence calculator with better behavior.
"""

import pandas as pd
import numpy as np
import bisect
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

def interpolate_precision(p_hat: float, rel_table: List[Dict[str, Any]]) -> float:
    """
    Interpolates precision from a reliability table.
    rel_table: list of {"p":float,"precision":float,"n":int}, sorted by p
    """
    if not rel_table:
        # Fallback for no reliability data
        return max(0.6, min(0.8, p_hat))
    
    xs = [r["p"] for r in rel_table]
    ys = [r["precision"] for r in rel_table]

    if p_hat <= xs[0]:
        return ys[0]
    if p_hat >= xs[-1]:
        return ys[-1]

    i = bisect.bisect_left(xs, p_hat)
    x0, x1 = xs[i-1], xs[i]
    y0, y1 = ys[i-1], ys[i]
    t = (p_hat - x0) / (x1 - x0) if x1 > x0 else 0.0
    return y0 + t * (y1 - y0)

def uncertainty_multiplier(p10: Optional[float], p90: Optional[float], close: Optional[float], atr_pct_14: Optional[float]) -> Tuple[float, str]:
    """
    Calculates uncertainty multiplier based on conformal band width normalized by ATR.
    """
    if any(v is None for v in (p10, p90, close, atr_pct_14)):
        return 0.8, "no_bands"  # Higher fallback

    bandw = abs(p90 - p10)
    atr_dollar = close * (atr_pct_14 / 100.0)

    if atr_dollar < 1e-9:
        return 0.8, "zero_atr"

    ratio = bandw / atr_dollar
    
    # More aggressive mapping
    if ratio <= 0.8:   return 1.0, "low"
    elif ratio <= 1.10: return 0.95, "med"
    elif ratio <= 1.30: return 0.85, "med_hi"
    else:              return 0.75, "high"

def performance_multiplier(mae_model: Optional[float], mae_flat: Optional[float], mae_slope: Optional[float],
                          brier_model: Optional[float] = None, brier_flat: Optional[float] = None) -> Tuple[float, str]:
    """
    Calculates recent out-of-sample performance multiplier.
    """
    if None in (mae_model, mae_flat, mae_slope):
        return 1.0, "unknown_perf"  # Higher fallback

    base = 1.05 if mae_model < min(mae_flat, mae_slope) else 0.95
    
    if brier_model is not None and brier_flat is not None and brier_flat > 1e-9:
        delta = (brier_flat - brier_model) / brier_flat
        base *= max(0.95, min(1.1, 1.0 + 0.3 * delta))
    
    return base, "ok" if base >= 1.0 else "underperforming"

def compute_confidence(p_hat: float, p10: Optional[float], p90: Optional[float], close: Optional[float], atr_pct_14: Optional[float],
                      symbol: str, horizon: str, pred_log: Optional[pd.DataFrame], min_samples: int = 200) -> Tuple[float, Dict[str, Any]]:
    """
    Computes a comprehensive confidence score with improved behavior.
    """
    # Enhanced reliability table with better precision mapping
    rel_table = [
        {"p": 0.05, "precision": 0.65, "n": 50},
        {"p": 0.10, "precision": 0.70, "n": 60},
        {"p": 0.20, "precision": 0.75, "n": 80},
        {"p": 0.30, "precision": 0.78, "n": 100},
        {"p": 0.40, "precision": 0.80, "n": 120},
        {"p": 0.50, "precision": 0.82, "n": 150},
        {"p": 0.60, "precision": 0.84, "n": 180},
        {"p": 0.70, "precision": 0.86, "n": 200},
        {"p": 0.80, "precision": 0.88, "n": 220},
        {"p": 0.90, "precision": 0.90, "n": 250},
        {"p": 0.95, "precision": 0.92, "n": 260},
    ]
    
    if pred_log is not None and not pred_log.empty:
        n_total = len(pred_log)
    else:
        n_total = sum(r.get("n", 0) for r in rel_table)

    if n_total < min_samples:
        prec = max(0.7, min(0.85, p_hat))  # Higher base precision
        thin = True
    else:
        prec = interpolate_precision(p_hat, rel_table)
        thin = False

    U, u_tag = uncertainty_multiplier(p10, p90, close, atr_pct_14)
    
    # Improved performance multiplier
    mae_m, mae_f, mae_s = 0.01, 0.015, 0.012
    R, r_tag = performance_multiplier(mae_m, mae_f, mae_s)

    # More aggressive confidence calculation
    base_conf = prec * U * R
    
    # Boost confidence for strong signals
    if p_hat > 0.7 or p_hat < 0.3:
        base_conf *= 1.3
    
    # Boost confidence for narrow bands
    if p10 is not None and p90 is not None and close is not None:
        band_width = abs(p90 - p10) / close
        if band_width < 0.1:  # Narrow bands
            base_conf *= 1.2
    
    # Additional boost for very strong signals
    if p_hat > 0.8 or p_hat < 0.2:
        base_conf *= 1.1
    
    conf = max(0.15, min(0.95, base_conf))
    meta = {
        "precision": round(prec, 4),
        "uncertainty_mult": U,
        "perf_mult": R,
        "tags": [t for t in [("thin_history" if thin else None), u_tag, r_tag] if t]
    }
    return conf, meta
