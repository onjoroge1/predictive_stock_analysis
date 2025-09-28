#!/usr/bin/env python3
"""
ConformalWrapper - Unified interface for conformal predictors.
Handles both dict-based and object-based conformal predictors.
"""

import numpy as np
from typing import Dict, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)

class ConformalWrapper:
    """
    Unified wrapper for conformal predictors that handles both dict and object formats.
    
    Provides a consistent interface for return-space quantile predictions.
    """
    
    def __init__(self, obj: Any):
        """
        Initialize wrapper with conformal predictor object or dict.
        
        Args:
            obj: Either a MultiQuantileConformalPredictor object or a dict
        """
        self.obj = obj
        self.is_dict = isinstance(obj, dict)
        
        if self.is_dict:
            logger.info("Initialized ConformalWrapper with dict-based predictor")
        else:
            logger.info("Initialized ConformalWrapper with object-based predictor")
    
    def ret_quantiles(self, p_up: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get return-space quantiles (p10, p50, p90).
        
        Args:
            p_up: Probability of up movement (optional, for object-based predictors)
            
        Returns:
            Tuple of (ret_p10, ret_p50, ret_p90) arrays in return space
        """
        
        if self.is_dict:
            return self._get_dict_quantiles()
        else:
            return self._get_object_quantiles(p_up)
    
    def _get_dict_quantiles(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract quantiles from dict-based conformal predictor."""
        
        # Handle legacy dict format with 'quantile', 'alpha', 'residuals'
        if 'quantile' in self.obj:
            # Legacy format - reconstruct quantiles from residuals
            residuals = self.obj.get('residuals', np.array([]))
            alpha = self.obj.get('alpha', 0.1)
            
            if len(residuals) > 0:
                # Convert residuals to return-space quantiles
                # Use empirical quantiles of residuals
                q10 = np.quantile(residuals, 0.1)
                q50 = np.quantile(residuals, 0.5) 
                q90 = np.quantile(residuals, 0.9)
                
                # Convert to return space (negative for lower bound, positive for upper)
                ret_p10 = np.array([-q90])  # 10th percentile lower bound
                ret_p50 = np.array([q50])   # Median
                ret_p90 = np.array([q90])   # 90th percentile upper bound
                
                return ret_p10, ret_p50, ret_p90
        
        # If we have pre-computed return quantiles
        ret_p10 = self.obj.get('ret_p10', np.array([-0.02]))  # -2% default
        ret_p50 = self.obj.get('ret_p50', np.array([0.0]))    # 0% default  
        ret_p90 = self.obj.get('ret_p90', np.array([0.02]))   # +2% default
        
        # Ensure we return floats, not arrays, and in return space
        return (float(ret_p10[0]) if hasattr(ret_p10, '__len__') else float(ret_p10),
                float(ret_p50[0]) if hasattr(ret_p50, '__len__') else float(ret_p50),
                float(ret_p90[0]) if hasattr(ret_p90, '__len__') else float(ret_p90))
    
    def _get_object_quantiles(self, p_up: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract quantiles from object-based conformal predictor."""
        
        if hasattr(self.obj, 'predict_quantiles'):
            # Use the object's predict_quantiles method
            quantile_dict = self.obj.predict_quantiles(p_up or np.array([0.5]), 'h10')
            
            ret_p10 = quantile_dict.get(0.1, np.array([-0.02]))
            ret_p50 = quantile_dict.get(0.5, np.array([0.0]))
            ret_p90 = quantile_dict.get(0.9, np.array([0.02]))
            
            return ret_p10, ret_p50, ret_p90
        else:
            # Fallback to volatility-based estimates
            logger.warning("Object-based predictor missing predict_quantiles method")
            return np.array([-0.02]), np.array([0.0]), np.array([0.02])
    
    def has_valid_quantiles(self) -> bool:
        """Check if the wrapped predictor has valid quantiles."""
        
        try:
            ret_p10, ret_p50, ret_p90 = self.ret_quantiles()
            
            # Check for reasonable values
            if (np.all(np.isfinite(ret_p10)) and 
                np.all(np.isfinite(ret_p50)) and 
                np.all(np.isfinite(ret_p90)) and
                np.all(ret_p10 <= ret_p50) and
                np.all(ret_p50 <= ret_p90)):
                return True
            else:
                return False
                
        except Exception as e:
            logger.warning(f"Error checking quantiles: {e}")
            return False
    
    def get_uncertainty_multiplier(self) -> float:
        """Get uncertainty multiplier based on band width."""
        
        try:
            ret_p10, ret_p50, ret_p90 = self.ret_quantiles()
            
            # Calculate band width as fraction of median
            band_width = np.abs(ret_p90[0] - ret_p10[0])
            
            # Convert to uncertainty multiplier (narrower bands = higher confidence)
            # Typical daily volatility is ~2%, so normalize by that
            typical_vol = 0.02
            uncertainty_mult = min(1.0, typical_vol / max(band_width, 0.001))
            
            return uncertainty_mult
            
        except Exception:
            return 0.5  # Default moderate uncertainty
