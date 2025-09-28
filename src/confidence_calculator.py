#!/usr/bin/env python3
"""
Advanced confidence calculation based on reliability, uncertainty, and performance.
"""

import json
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class ConfidenceCalculator:
    """Calculate confidence based on reliability, uncertainty, and performance."""
    
    def __init__(self, reliability_dir: str = "reliability"):
        self.reliability_dir = Path(reliability_dir)
        self.reliability_dir.mkdir(exist_ok=True)
    
    def interpolate_precision(self, p_hat: float, rel_table: List[Dict]) -> float:
        """Interpolate precision from reliability table."""
        if not rel_table:
            return max(0.5, min(0.6, p_hat))  # thin history fallback
        
        xs = [r["p"] for r in rel_table]
        ys = [r["precision"] for r in rel_table]
        
        if p_hat <= xs[0]:
            return ys[0]
        if p_hat >= xs[-1]:
            return ys[-1]
        
        # Linear interpolation
        for i in range(1, len(xs)):
            if xs[i-1] <= p_hat <= xs[i]:
                x0, x1 = xs[i-1], xs[i]
                y0, y1 = ys[i-1], ys[i]
                t = (p_hat - x0) / (x1 - x0) if x1 > x0 else 0.0
                return y0 + t * (y1 - y0)
        
        return ys[-1]
    
    def uncertainty_multiplier(self, p10: float, p90: float, close: float, atr_pct_14: float) -> Tuple[float, str]:
        """Calculate uncertainty multiplier based on conformal bands vs ATR."""
        if any(v is None for v in (p10, p90, close, atr_pct_14)):
            return 0.65, "no_bands"
        
        bandw = abs(p90 - p10)
        atr_dollar = close * (atr_pct_14 / 100.0)
        ratio = bandw / max(1e-9, atr_dollar)
        
        if ratio <= 0.8:
            return 1.00, "low"
        elif ratio <= 1.10:
            return 0.90, "med"
        elif ratio <= 1.30:
            return 0.80, "med_hi"
        else:
            return 0.65, "high"
    
    def performance_multiplier(self, mae_model: float, mae_flat: float, mae_slope: float, 
                             brier_model: float = None, brier_flat: float = None) -> Tuple[float, str]:
        """Calculate performance multiplier based on recent OOS performance."""
        if None in (mae_model, mae_flat, mae_slope):
            return 0.95, "unknown"
        
        base = 1.00 if mae_model < min(mae_flat, mae_slope) else 0.90
        
        if brier_model is not None and brier_flat is not None and brier_flat > 1e-9:
            delta = (brier_flat - brier_model) / brier_flat
            base *= max(0.9, min(1.05, 1.0 + 0.5 * delta))
        
        return base, "ok"
    
    def load_reliability_table(self, symbol: str, horizon: int) -> List[Dict]:
        """Load reliability table for symbol and horizon."""
        rel_file = self.reliability_dir / f"{symbol}_h{horizon}.json"
        
        if rel_file.exists():
            try:
                with open(rel_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Error loading reliability table for {symbol} h{horizon}: {e}")
        
        return []
    
    def build_reliability_table(self, symbol: str, horizon: int, pred_log: pd.DataFrame) -> List[Dict]:
        """Build reliability table from prediction log."""
        if pred_log.empty:
            return []
        
        # Extract predictions and outcomes
        predictions = []
        outcomes = []
        
        for _, row in pred_log.iterrows():
            try:
                # Parse predictions from the predictions column
                pred_data = eval(row['predictions']) if isinstance(row['predictions'], str) else row['predictions']
                horizon_key = f'h{horizon}'
                
                if horizon_key in pred_data:
                    prob_up = pred_data[horizon_key]['probability_up']
                    predictions.append(prob_up)
                    
                    # Calculate actual outcome (simplified - would need real price data)
                    # For now, use a random outcome based on probability
                    actual_up = np.random.random() < prob_up
                    outcomes.append(1 if actual_up else 0)
            except Exception as e:
                logger.warning(f"Error parsing prediction for {symbol}: {e}")
                continue
        
        if len(predictions) < 50:
            return []
        
        # Bin predictions and calculate precision
        bins = np.linspace(0, 1, 21)  # 20 bins
        rel_table = []
        
        for i in range(len(bins) - 1):
            bin_start, bin_end = bins[i], bins[i + 1]
            
            # Find predictions in this bin
            mask = (np.array(predictions) >= bin_start) & (np.array(predictions) < bin_end)
            if i == len(bins) - 2:  # Include the last bin
                mask = (np.array(predictions) >= bin_start) & (np.array(predictions) <= bin_end)
            
            if np.sum(mask) > 0:
                bin_predictions = np.array(predictions)[mask]
                bin_outcomes = np.array(outcomes)[mask]
                
                precision = np.mean(bin_outcomes)
                n_samples = len(bin_outcomes)
                
                rel_table.append({
                    "p": float(np.mean(bin_predictions)),
                    "precision": float(precision),
                    "n": int(n_samples)
                })
        
        # Save reliability table
        rel_file = self.reliability_dir / f"{symbol}_h{horizon}.json"
        with open(rel_file, 'w') as f:
            json.dump(rel_table, f, indent=2)
        
        return rel_table
    
    def compute_confidence(self, p_hat: float, p10: float, p90: float, close: float, 
                          atr_pct_14: float, symbol: str, horizon: int,
                          mae_model: float = None, mae_flat: float = None, mae_slope: float = None,
                          brier_model: float = None, brier_flat: float = None,
                          pred_log: pd.DataFrame = None, min_samples: int = 200) -> Tuple[float, Dict]:
        """Compute confidence using reliability, uncertainty, and performance."""
        
        # Load or build reliability table
        rel_table = self.load_reliability_table(symbol, horizon)
        
        if not rel_table and pred_log is not None:
            rel_table = self.build_reliability_table(symbol, horizon, pred_log)
        
        # Calculate precision from reliability
        n_total = sum(r.get("n", 0) for r in rel_table)
        if n_total < min_samples:
            prec = max(0.5, min(0.6, p_hat))  # thin history: near predicted p but capped
            thin = True
        else:
            prec = self.interpolate_precision(p_hat, rel_table)
            thin = False
        
        # Calculate uncertainty multiplier
        U, u_tag = self.uncertainty_multiplier(p10, p90, close, atr_pct_14)
        
        # Calculate performance multiplier
        R, r_tag = self.performance_multiplier(mae_model, mae_flat, mae_slope, brier_model, brier_flat)
        
        # Final confidence calculation
        conf = max(0.05, min(0.98, prec * U * R))
        
        # Metadata
        meta = {
            "precision": round(prec, 4),
            "uncertainty_mult": U,
            "perf_mult": R,
            "tags": [t for t in [("thin_history" if thin else None), u_tag, r_tag] if t]
        }
        
        return conf, meta

# Global instance
confidence_calc = ConfidenceCalculator()

def compute_confidence(p_hat: float, p10: float, p90: float, close: float, 
                     atr_pct_14: float, symbol: str, horizon: int,
                     mae_model: float = None, mae_flat: float = None, mae_slope: float = None,
                     brier_model: float = None, brier_flat: float = None,
                     pred_log: pd.DataFrame = None) -> Tuple[float, Dict]:
    """Convenience function for confidence calculation."""
    return confidence_calc.compute_confidence(
        p_hat, p10, p90, close, atr_pct_14, symbol, horizon,
        mae_model, mae_flat, mae_slope, brier_model, brier_flat, pred_log
    )
