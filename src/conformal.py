import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import logging
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

class SplitConformalPredictor:
    """Split conformal prediction for uncertainty quantification."""
    
    def __init__(self, alpha: float = 0.1):
        """
        Initialize conformal predictor.
        
        Args:
            alpha: Miscoverage level (e.g., 0.1 for 90% coverage)
        """
        self.alpha = alpha
        self.quantiles = {}  # Store quantiles for each horizon
        self.fitted = False
        
    def compute_nonconformity_scores(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute nonconformity scores (absolute residuals)."""
        return np.abs(y_true - y_pred)
    
    def fit(self, y_true: np.ndarray, y_pred: np.ndarray, horizon: str):
        """
        Fit conformal predictor on calibration data.
        
        Args:
            y_true: True values from calibration set
            y_pred: Predicted values from calibration set
            horizon: Prediction horizon identifier
        """
        
        # Remove NaN values
        valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[valid_mask]
        y_pred_clean = y_pred[valid_mask]
        
        if len(y_true_clean) == 0:
            logger.warning(f"No valid samples for conformal fitting at horizon {horizon}")
            return
        
        # Compute nonconformity scores
        scores = self.compute_nonconformity_scores(y_true_clean, y_pred_clean)
        
        # Calculate quantile for desired coverage
        n = len(scores)
        q_level = (1 - self.alpha) * (n + 1) / n
        quantile = np.quantile(scores, q_level)
        
        self.quantiles[horizon] = quantile
        self.fitted = True
        
        logger.info(f"Fitted conformal predictor for horizon {horizon}: "
                   f"quantile={quantile:.6f}, coverage_target={1-self.alpha:.2f}")
    
    def predict_intervals(self, y_pred: np.ndarray, horizon: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict conformal intervals.
        
        Args:
            y_pred: Point predictions
            horizon: Prediction horizon identifier
            
        Returns:
            Tuple of (lower_bounds, upper_bounds)
        """
        
        if not self.fitted or horizon not in self.quantiles:
            logger.error(f"Conformal predictor not fitted for horizon {horizon}")
            return np.full_like(y_pred, np.nan), np.full_like(y_pred, np.nan)
        
        quantile = self.quantiles[horizon]
        
        lower_bounds = y_pred - quantile
        upper_bounds = y_pred + quantile
        
        return lower_bounds, upper_bounds

class MultiQuantileConformalPredictor:
    """Conformal predictor for multiple quantile levels operating in RETURN SPACE."""
    
    def __init__(self, quantile_levels: List[float] = [0.1, 0.5, 0.9]):
        """
        Initialize multi-quantile conformal predictor.
        
        Args:
            quantile_levels: List of quantile levels (e.g., [0.1, 0.5, 0.9])
        """
        self.quantile_levels = quantile_levels
        self.score_quantiles = {}  # Store score quantiles for each horizon
        self.fitted = False
        
    def fit(self, y_true: np.ndarray, y_pred: np.ndarray, horizon: str):
        """Fit conformal predictor for multiple quantiles."""
        
        # Remove NaN values
        valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[valid_mask]
        y_pred_clean = y_pred[valid_mask]
        
        if len(y_true_clean) == 0:
            logger.warning(f"No valid samples for conformal fitting at horizon {horizon}")
            return
        
        # Compute nonconformity scores
        scores = np.abs(y_true_clean - y_pred_clean)
        
        # Calculate quantiles for all levels
        quantiles = {}
        for q_level in self.quantile_levels:
            if q_level == 0.5:
                # For median, use the actual quantile
                quantiles[q_level] = np.quantile(scores, q_level)
            else:
                # For conformal prediction intervals
                n = len(scores)
                adjusted_level = q_level * (n + 1) / n
                quantiles[q_level] = np.quantile(scores, min(adjusted_level, 1.0))
        
        self.score_quantiles[horizon] = quantiles
        self.fitted = True
        
        logger.info(f"Fitted multi-quantile conformal predictor for horizon {horizon}")
    
    def predict_quantiles(self, y_pred: np.ndarray, horizon: str) -> Dict[float, np.ndarray]:
        """Predict multiple quantiles."""
        
        if not self.fitted or horizon not in self.score_quantiles:
            logger.error(f"Conformal predictor not fitted for horizon {horizon}")
            return {q: np.full_like(y_pred, np.nan) for q in self.quantile_levels}
        
        quantiles = self.score_quantiles[horizon]
        predictions = {}
        
        for q_level in self.quantile_levels:
            if q_level == 0.5:
                # Median prediction (center)
                predictions[q_level] = y_pred
            elif q_level < 0.5:
                # Lower quantile
                predictions[q_level] = y_pred - quantiles[q_level]
            else:
                # Upper quantile
                predictions[q_level] = y_pred + quantiles[q_level]
        
        return predictions

class AdaptiveConformalPredictor:
    """Adaptive conformal predictor with rolling window calibration."""
    
    def __init__(self, window_size: int = 1000, alpha: float = 0.1):
        """
        Initialize adaptive conformal predictor.
        
        Args:
            window_size: Size of rolling calibration window
            alpha: Miscoverage level
        """
        self.window_size = window_size
        self.alpha = alpha
        self.calibration_data = {}  # Store calibration data for each horizon
        self.current_quantiles = {}
        
    def update(self, y_true: float, y_pred: float, horizon: str):
        """Update calibration data with new observation."""
        
        if horizon not in self.calibration_data:
            self.calibration_data[horizon] = {
                'y_true': [],
                'y_pred': []
            }
        
        # Add new observation
        self.calibration_data[horizon]['y_true'].append(y_true)
        self.calibration_data[horizon]['y_pred'].append(y_pred)
        
        # Maintain window size
        if len(self.calibration_data[horizon]['y_true']) > self.window_size:
            self.calibration_data[horizon]['y_true'].pop(0)
            self.calibration_data[horizon]['y_pred'].pop(0)
        
        # Recompute quantile
        self._recompute_quantile(horizon)
    
    def _recompute_quantile(self, horizon: str):
        """Recompute conformal quantile for given horizon."""
        
        data = self.calibration_data[horizon]
        
        if len(data['y_true']) < 10:  # Need minimum samples
            return
        
        y_true = np.array(data['y_true'])
        y_pred = np.array(data['y_pred'])
        
        # Compute nonconformity scores
        scores = np.abs(y_true - y_pred)
        
        # Calculate quantile
        n = len(scores)
        q_level = (1 - self.alpha) * (n + 1) / n
        quantile = np.quantile(scores, q_level)
        
        self.current_quantiles[horizon] = quantile
    
    def predict_interval(self, y_pred: float, horizon: str) -> Tuple[float, float]:
        """Predict conformal interval for single prediction."""
        
        if horizon not in self.current_quantiles:
            # Return wide interval if not calibrated
            return y_pred - 0.1, y_pred + 0.1
        
        quantile = self.current_quantiles[horizon]
        return y_pred - quantile, y_pred + quantile

def evaluate_coverage(y_true: np.ndarray, lower_bounds: np.ndarray, 
                     upper_bounds: np.ndarray) -> Dict[str, float]:
    """Evaluate conformal prediction coverage."""
    
    # Remove NaN values
    valid_mask = ~(np.isnan(y_true) | np.isnan(lower_bounds) | np.isnan(upper_bounds))
    
    if not valid_mask.any():
        return {'coverage': 0.0, 'width_mean': 0.0, 'width_std': 0.0}
    
    y_true_clean = y_true[valid_mask]
    lower_clean = lower_bounds[valid_mask]
    upper_clean = upper_bounds[valid_mask]
    
    # Coverage: proportion of true values within intervals
    coverage = np.mean((y_true_clean >= lower_clean) & (y_true_clean <= upper_clean))
    
    # Interval width statistics
    widths = upper_clean - lower_clean
    width_mean = np.mean(widths)
    width_std = np.std(widths)
    
    return {
        'coverage': coverage,
        'width_mean': width_mean,
        'width_std': width_std,
        'n_samples': len(y_true_clean)
    }

def fit_conformal_predictors(y_true_dict: Dict[str, np.ndarray], 
                           y_pred_dict: Dict[str, np.ndarray],
                           quantile_levels: List[float] = [0.1, 0.5, 0.9]) -> Dict[str, MultiQuantileConformalPredictor]:
    """Fit conformal predictors for all horizons."""
    
    predictors = {}
    
    for horizon in y_true_dict.keys():
        if horizon.startswith('y_reg_h'):
            horizon_name = horizon.replace('y_reg_h', 'h')
            
            # Create and fit predictor
            predictor = MultiQuantileConformalPredictor(quantile_levels)
            predictor.fit(y_true_dict[horizon], y_pred_dict[horizon], horizon_name)
            
            predictors[horizon_name] = predictor
            
            logger.info(f"Fitted conformal predictor for horizon {horizon_name}")
    
    return predictors
