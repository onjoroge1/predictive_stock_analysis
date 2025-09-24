import pandas as pd
import numpy as np
from typing import List, Union
import logging

logger = logging.getLogger(__name__)

def make_labels(df: pd.DataFrame, horizons: List[Union[str, int]], 
               mode: str = "future_return") -> pd.DataFrame:
    """
    Create multi-horizon labels for prediction.
    
    Args:
        df: DataFrame with OHLCV data
        horizons: List of prediction horizons (number of bars ahead)
        mode: "future_return" or "future_price"
        
    Returns:
        DataFrame with regression and classification labels
    """
    
    if df.empty:
        return pd.DataFrame()
    
    df = df.copy()
    labels_df = pd.DataFrame(index=df.index)
    
    # Ensure we have the required columns
    if 'close' not in df.columns:
        logger.error("DataFrame must contain 'close' column")
        return pd.DataFrame()
    
    close_prices = df['close']
    
    for horizon in horizons:
        h = int(horizon)
        
        if mode == "future_return":
            # Calculate future returns (percentage change)
            future_close = close_prices.shift(-h)
            returns = (future_close - close_prices) / close_prices
            
            # Regression label (continuous returns)
            labels_df[f'y_reg_h{h}'] = returns
            
            # Classification label (direction: 1 if up, 0 if down)
            labels_df[f'y_cls_h{h}'] = (returns > 0).astype(int)
            
        elif mode == "future_price":
            # Calculate future price delta
            future_close = close_prices.shift(-h)
            price_delta = future_close - close_prices
            
            # Regression label (price delta)
            labels_df[f'y_reg_h{h}'] = price_delta
            
            # Classification label (direction: 1 if up, 0 if down)
            labels_df[f'y_cls_h{h}'] = (price_delta > 0).astype(int)
            
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'future_return' or 'future_price'")
    
    # Drop the last h rows since they won't have labels
    max_horizon = max([int(h) for h in horizons])
    labels_df = labels_df.iloc[:-max_horizon]
    
    logger.info(f"Created labels for horizons {horizons} with {len(labels_df)} samples")
    
    return labels_df

def make_path_labels(df: pd.DataFrame, horizons: List[Union[str, int]], 
                    mode: str = "future_return") -> pd.DataFrame:
    """
    Create path labels for TCN model (sequence of future values).
    
    Args:
        df: DataFrame with OHLCV data
        horizons: List of prediction horizons
        mode: "future_return" or "future_price"
        
    Returns:
        DataFrame with path labels (sequences)
    """
    
    if df.empty:
        return pd.DataFrame()
    
    df = df.copy()
    path_labels = pd.DataFrame(index=df.index)
    
    close_prices = df['close']
    
    for horizon in horizons:
        h = int(horizon)
        path_values = []
        
        for i in range(len(df)):
            # Get sequence of future values up to horizon h
            future_sequence = []
            
            for step in range(1, h + 1):
                if i + step < len(df):
                    current_price = close_prices.iloc[i]
                    future_price = close_prices.iloc[i + step]
                    
                    if mode == "future_return":
                        value = (future_price - current_price) / current_price
                    else:  # future_price
                        value = future_price - current_price
                    
                    future_sequence.append(value)
                else:
                    future_sequence.append(np.nan)
            
            path_values.append(future_sequence)
        
        # Store as list column (will be used for TCN training)
        path_labels[f'y_path_h{h}'] = path_values
    
    # Drop rows without complete paths
    max_horizon = max([int(h) for h in horizons])
    path_labels = path_labels.iloc[:-max_horizon]
    
    logger.info(f"Created path labels for horizons {horizons} with {len(path_labels)} samples")
    
    return path_labels

def validate_labels(labels_df: pd.DataFrame, features_df: pd.DataFrame) -> bool:
    """
    Validate that labels don't have temporal leakage.
    
    Args:
        labels_df: DataFrame with labels
        features_df: DataFrame with features
        
    Returns:
        True if validation passes
    """
    
    # Check index alignment
    if not labels_df.index.equals(features_df.index):
        logger.warning("Labels and features indices don't match")
        return False
    
    # Check for future information in features
    # This is a basic check - more sophisticated checks could be added
    feature_cols = features_df.columns.tolist()
    suspicious_cols = [col for col in feature_cols if 'future' in col.lower()]
    
    if suspicious_cols:
        logger.warning(f"Suspicious feature columns detected: {suspicious_cols}")
        return False
    
    # Check label statistics
    for col in labels_df.columns:
        if col.startswith('y_reg'):
            # Check for extreme values in regression labels
            q99 = labels_df[col].quantile(0.99)
            q01 = labels_df[col].quantile(0.01)
            
            if abs(q99) > 1.0 or abs(q01) > 1.0:  # More than 100% return
                logger.warning(f"Extreme values detected in {col}: q01={q01:.4f}, q99={q99:.4f}")
        
        elif col.startswith('y_cls'):
            # Check class balance
            class_dist = labels_df[col].value_counts(normalize=True)
            min_class_pct = class_dist.min()
            
            if min_class_pct < 0.3:  # Less than 30% for minority class
                logger.warning(f"Class imbalance in {col}: {class_dist.to_dict()}")
    
    logger.info("Label validation completed")
    return True

def get_label_stats(labels_df: pd.DataFrame) -> dict:
    """Get statistics about the labels."""
    stats = {}
    
    for col in labels_df.columns:
        if col.startswith('y_reg'):
            stats[col] = {
                'mean': labels_df[col].mean(),
                'std': labels_df[col].std(),
                'min': labels_df[col].min(),
                'max': labels_df[col].max(),
                'q25': labels_df[col].quantile(0.25),
                'q50': labels_df[col].quantile(0.50),
                'q75': labels_df[col].quantile(0.75)
            }
        elif col.startswith('y_cls'):
            value_counts = labels_df[col].value_counts()
            total = len(labels_df[col].dropna())
            stats[col] = {
                'class_0_pct': value_counts.get(0, 0) / total if total > 0 else 0.0,
                'class_1_pct': value_counts.get(1, 0) / total if total > 0 else 0.0,
                'total_samples': total
            }
    
    return stats
