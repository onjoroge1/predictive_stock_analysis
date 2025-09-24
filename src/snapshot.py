"""
Prediction snapshotting to prevent repainting and enable honest evaluation.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
import logging
import json

logger = logging.getLogger(__name__)

class PredictionSnapshot:
    """Handle prediction snapshotting and metrics tracking."""
    
    def __init__(self, output_dir: str = "artifacts"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def log_prediction(self, symbol: str, interval: str, timestamp: pd.Timestamp, 
                      close_price: float, predictions: Dict[str, Any]) -> None:
        """
        Log a prediction snapshot to prevent repainting.
        
        Args:
            symbol: Stock symbol
            interval: Data interval (e.g., "1day")
            timestamp: Prediction timestamp
            close_price: Current close price
            predictions: Dict with predictions by horizon
        """
        
        # Create prediction log row
        row = {
            'timestamp': timestamp,
            'close_t': close_price,
        }
        
        # Add predictions for each horizon
        for horizon, pred_data in predictions.items():
            if pred_data and isinstance(pred_data, dict):
                # Store predictions in RETURN SPACE for consistency
                row[f'expected_return_{horizon}'] = pred_data.get('expected_return', np.nan)
                row[f'p_up_{horizon}'] = pred_data.get('probability_up', np.nan)
                row[f'direction_{horizon}'] = pred_data.get('direction_pred', 0)
                # Return bands (conformal prediction in return space)
                row[f'ret_p10_{horizon}'] = pred_data.get('band_p10', np.nan)
                row[f'ret_p50_{horizon}'] = pred_data.get('band_p50', np.nan) 
                row[f'ret_p90_{horizon}'] = pred_data.get('band_p90', np.nan)
                row[f'confidence_{horizon}'] = pred_data.get('confidence', 0.0)
                # Optional: Store price equivalent for display (but primary data is returns)
                row[f'pred_price_{horizon}'] = pred_data.get('predicted_price', np.nan)
                
        # Add regime and metadata
        row.update({
            'regime_vol': predictions.get('regime', {}).get('vol', 'unknown'),
            'regime_trend': predictions.get('regime', {}).get('trend', 'unknown'),
            'band_width_norm_h10': predictions.get('band_width_norm_h10', np.nan),
            'model_version': predictions.get('model_version', 'v1'),
            'schema': 'v1'
        })
        
        # Append to prediction log
        log_file = os.path.join(self.output_dir, f"preds_log_{symbol}_{interval}.csv")
        
        # Create dataframe and append
        df_row = pd.DataFrame([row])
        
        if os.path.exists(log_file):
            # Append to existing file
            df_row.to_csv(log_file, mode='a', header=False, index=False)
        else:
            # Create new file with header
            df_row.to_csv(log_file, mode='w', header=True, index=False)
            
        logger.info(f"Logged prediction for {symbol} at {timestamp}")
    
    def get_prediction_log(self, symbol: str, interval: str) -> Optional[pd.DataFrame]:
        """Load prediction log for a symbol with robust error handling."""
        log_file = os.path.join(self.output_dir, f"preds_log_{symbol}_{interval}.csv")
        
        if os.path.exists(log_file):
            try:
                # First try standard parsing
                df = pd.read_csv(log_file, parse_dates=['timestamp'])
                return df
            except pd.errors.ParserError as e:
                logger.warning(f"Parser error loading {symbol} log: {e}")
                try:
                    # Try with error handling for malformed lines
                    df = pd.read_csv(log_file, parse_dates=['timestamp'], 
                                   on_bad_lines='skip', engine='python')
                    logger.info(f"Recovered {len(df)} rows from {symbol} log (skipped bad lines)")
                    return df
                except Exception as e2:
                    logger.error(f"Failed to recover {symbol} log: {e2}")
                    # Backup broken file and return empty
                    backup_file = log_file.replace('.csv', '_backup.csv')
                    os.rename(log_file, backup_file)
                    logger.info(f"Backed up broken log to {backup_file}")
                    return pd.DataFrame()
            except Exception as e:
                logger.error(f"Error loading prediction log for {symbol}: {e}")
        
        return None
    
    def save_forecast_json(self, symbol: str, interval: str, forecast_data: Dict[str, Any]) -> str:
        """
        Save forecast in JSON format for dashboard consumption.
        
        Args:
            symbol: Stock symbol
            interval: Data interval
            forecast_data: Forecast data dictionary
            
        Returns:
            Path to saved file
        """
        
        forecast_data.update({
            'schema': 'v1',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'symbol': symbol,
            'interval': interval
        })
        
        output_file = os.path.join(self.output_dir, f"{symbol}_{interval}_forecast.json")
        
        with open(output_file, 'w') as f:
            json.dump(forecast_data, f, indent=2, default=str)
            
        logger.info(f"Saved forecast JSON for {symbol} to {output_file}")
        return output_file

class BaselineModels:
    """Simple baseline models for comparison."""
    
    @staticmethod
    def flat_baseline(close_prices: pd.Series, horizon: int) -> float:
        """Flat baseline: predict current price."""
        return close_prices.iloc[-1]
    
    @staticmethod
    def slope_baseline(close_prices: pd.Series, horizon: int, lookback: int = 20) -> float:
        """Linear regression baseline over last N bars."""
        if len(close_prices) < lookback:
            return close_prices.iloc[-1]
            
        recent_prices = close_prices.tail(lookback)
        x = np.arange(len(recent_prices))
        
        # Simple linear regression
        slope = np.polyfit(x, recent_prices, 1)[0]
        
        # Project forward
        return recent_prices.iloc[-1] + slope * horizon
    
    @staticmethod
    def get_baseline_predictions(close_prices: pd.Series, horizons: List[int]) -> Dict[str, Dict[str, float]]:
        """Get baseline predictions for all horizons."""
        baselines = {}
        
        for h in horizons:
            flat_pred = BaselineModels.flat_baseline(close_prices, h)
            slope_pred = BaselineModels.slope_baseline(close_prices, h)
            
            baselines[f'h{h}'] = {
                'flat': flat_pred,
                'slope': slope_pred,
                'flat_return': 0.0,  # Flat assumes no change
                'slope_return': (slope_pred - close_prices.iloc[-1]) / close_prices.iloc[-1]
            }
            
        return baselines

class MetricsTracker:
    """Track rolling metrics for model performance."""
    
    def __init__(self, output_dir: str = "artifacts"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def compute_metrics(self, symbol: str, interval: str, lookback_bars: int = 250) -> Optional[Dict[str, Any]]:
        """
        Compute rolling metrics from prediction log.
        
        Args:
            symbol: Stock symbol
            interval: Data interval  
            lookback_bars: Number of bars for rolling metrics
            
        Returns:
            Dictionary of metrics
        """
        
        # Load prediction log
        snapshot = PredictionSnapshot(self.output_dir)
        pred_log = snapshot.get_prediction_log(symbol, interval)
        
        if pred_log is None or len(pred_log) < lookback_bars:
            logger.warning(f"Insufficient prediction history for {symbol}")
            return None
            
        # Get recent predictions
        recent_preds = pred_log.tail(lookback_bars).copy()
        
        metrics = {
            'symbol': symbol,
            'interval': interval,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'sample_count': len(recent_preds),
            'horizons': {}
        }
        
        # Compute metrics for each horizon
        for horizon in [5, 10, 20]:
            h_key = f'h{horizon}'
            
            # Get columns for this horizon
            pred_col = f'pred_{h_key}'
            prob_col = f'p_up_{h_key}'
            dir_col = f'direction_{h_key}'
            
            if pred_col not in recent_preds.columns:
                continue
                
            # Filter out NaN predictions
            valid_mask = ~pd.isna(recent_preds[pred_col])
            valid_preds = recent_preds[valid_mask]
            
            if len(valid_preds) == 0:
                continue
            
            horizon_metrics = {
                'valid_samples': len(valid_preds),
                'mae': np.nan,
                'rmse': np.nan,
                'directional_accuracy': np.nan,
                'mean_confidence': np.nan
            }
            
            # Basic metrics on available data (realized outcomes filled separately)
            if prob_col in valid_preds.columns:
                probs = valid_preds[prob_col].dropna()
                if len(probs) > 0:
                    # Mean probability as proxy for confidence
                    horizon_metrics['mean_probability'] = probs.mean()
                    
            if f'confidence_{h_key}' in valid_preds.columns:
                conf = valid_preds[f'confidence_{h_key}'].dropna()
                if len(conf) > 0:
                    horizon_metrics['mean_confidence'] = conf.mean()
            
            metrics['horizons'][h_key] = horizon_metrics
        
        # Save metrics
        metrics_file = os.path.join(self.output_dir, f"metrics_{symbol}_{interval}.json")
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
            
        logger.info(f"Computed metrics for {symbol}: {len(recent_preds)} samples")
        return metrics

def fill_realized_outcomes(symbol: str, interval: str, price_data: pd.DataFrame, 
                          output_dir: str = "artifacts") -> None:
    """
    Backfill realized outcomes for predictions where t+h data is now available.
    
    Args:
        symbol: Stock symbol
        interval: Data interval
        price_data: Price data with close prices
        output_dir: Output directory
    """
    
    # Load prediction log
    snapshot = PredictionSnapshot(output_dir)
    pred_log = snapshot.get_prediction_log(symbol, interval)
    
    if pred_log is None:
        logger.warning(f"No prediction log found for {symbol}")
        return
        
    # Ensure timestamps are timezone-aware
    if pred_log['timestamp'].dt.tz is None:
        pred_log['timestamp'] = pd.to_datetime(pred_log['timestamp'], utc=True)
    
    # Match prediction timestamps with price data
    price_data = price_data.copy()
    if price_data.index.tz is None:
        price_data.index = price_data.index.tz_localize('UTC')
    
    updated_rows = []
    
    for idx, row in pred_log.iterrows():
        pred_time = row['timestamp']
        updated_row = row.copy()
        
        # Fill realized outcomes for each horizon
        for horizon in [5, 10, 20]:
            h_key = f'h{horizon}'
            realized_col = f'realized_{h_key}'
            error_col = f'error_{h_key}'
            
            # Skip if already filled
            if realized_col in row and not pd.isna(row.get(realized_col)):
                continue
                
            # Find price at t+horizon
            target_time = pred_time + pd.Timedelta(days=horizon)
            
            # Get closest available price
            close_prices_after = price_data[price_data.index >= target_time]['close']
            
            if len(close_prices_after) > 0:
                realized_price = close_prices_after.iloc[0]
                realized_return = (realized_price - row['close_t']) / row['close_t']
                
                # Store realized outcome
                updated_row[realized_col] = realized_return
                
                # Compute error if prediction exists
                pred_col = f'pred_{h_key}'
                if pred_col in row and not pd.isna(row.get(pred_col)):
                    error = realized_return - row[pred_col]
                    updated_row[error_col] = error
        
        updated_rows.append(updated_row)
    
    # Save updated prediction log
    updated_df = pd.DataFrame(updated_rows)
    log_file = os.path.join(output_dir, f"preds_log_{symbol}_{interval}.csv")
    updated_df.to_csv(log_file, index=False)
    
    logger.info(f"Updated realized outcomes for {symbol}")