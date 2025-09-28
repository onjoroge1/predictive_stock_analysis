#!/usr/bin/env python3
"""
Enhanced training pipeline with regression models and residual-based conformal prediction.
Adds LightGBMRegressor per horizon for actual return prediction.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import yaml
import pickle
import json
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV

# Add src to path
sys.path.append('src')

from data_ingest import sync_symbol, load_cached_data
from features import build_features, FEATURES
from labels import make_labels, validate_labels
from models_lgbm import LGBMDirectionModel
from utils import setup_logging, ensure_dirs

logger = setup_logging()

def load_config() -> Dict:
    """Load configuration from YAML file."""
    with open('config/settings.yaml', 'r') as f:
        return yaml.safe_load(f)

class LGBMRegressionModel:
    """LightGBM regression model for return prediction."""
    
    def __init__(self, config: dict):
        self.config = config
        self.models = {}  # Store models for each horizon
        self.feature_names = None
        
    def prepare_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LightGBM training."""
        # Handle missing values
        X_clean = X.fillna(X.mean())
        y_clean = y.fillna(0.0)  # Fill NaN returns with 0.0 instead of dropping
        
        # Align X and y
        common_index = X_clean.index.intersection(y_clean.index)
        X_aligned = X_clean.loc[common_index]
        y_aligned = y_clean.loc[common_index]
        
        # Ensure we have valid data
        if len(X_aligned) == 0 or len(y_aligned) == 0:
            raise ValueError("No valid data after alignment")
        
        self.feature_names = X_aligned.columns.tolist()
        
        return X_aligned.values, y_aligned.values
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                   X_valid: pd.DataFrame, y_valid: pd.Series, 
                   horizon: str) -> lgb.Booster:
        """Train LightGBM regression model for specific horizon."""
        
        # Prepare data
        X_train_arr, y_train_arr = self.prepare_data(X_train, y_train)
        X_valid_arr, y_valid_arr = self.prepare_data(X_valid, y_valid)
        
        # Prepare datasets
        train_data = lgb.Dataset(X_train_arr, label=y_train_arr)
        valid_data = lgb.Dataset(X_valid_arr, label=y_valid_arr, reference=train_data)
        
        # Parameters for regression
        params = {
            'objective': 'regression',
            'metric': ['rmse', 'mae'],
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': self.config.get('learning_rate', 0.03),
            'feature_fraction': 0.9,
            'bagging_fraction': self.config.get('subsample', 0.8),
            'bagging_freq': 5,
            'min_child_samples': 20,
            'verbose': -1,
            'random_state': 42
        }
        
        if self.config.get('max_depth', -1) > 0:
            params['max_depth'] = self.config['max_depth']
        
        # Train model
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, valid_data],
            valid_names=['train', 'valid'],
            num_boost_round=self.config.get('n_estimators', 600),
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=0)  # Suppress output
            ]
        )
        
        # Store model
        self.models[horizon] = model
        
        # Calculate metrics
        y_pred = model.predict(X_valid_arr, num_iteration=model.best_iteration)
        mae = np.mean(np.abs(y_valid_arr - y_pred))
        rmse = np.sqrt(np.mean((y_valid_arr - y_pred) ** 2))
        
        logger.info(f"Regression {horizon} - MAE: {mae:.4f}, RMSE: {rmse:.4f}")
        
        return model
    
    def predict(self, X: pd.DataFrame, horizon: str) -> np.ndarray:
        """Make predictions for specific horizon."""
        if horizon not in self.models:
            raise ValueError(f"No model trained for horizon {horizon}")
        
        X_clean = X.fillna(X.mean())
        X_arr = X_clean.values
        
        return self.models[horizon].predict(X_arr)
    
    def save_models(self, symbol: str, base_path: str = "models/checkpoints"):
        """Save all trained models."""
        os.makedirs(base_path, exist_ok=True)
        
        for horizon, model in self.models.items():
            model_path = os.path.join(base_path, f"lgbm_reg_{symbol}_{horizon}.txt")
            model.save_model(model_path)
            logger.info(f"Saved regression model: {model_path}")

def create_return_labels(df: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    """Create return labels for regression training."""
    labels = pd.DataFrame(index=df.index)
    
    for h in horizons:
        # Calculate log returns: log(close_{t+h} / close_t)
        future_close = df['close'].shift(-h)
        current_close = df['close']
        
        # Log return
        log_return = np.log(future_close / current_close)
        labels[f'return_h{h}'] = log_return
        
        logger.info(f"Created return labels for h{h}: {log_return.notna().sum()} valid samples")
    
    return labels

def create_residual_conformal_predictor(regressor, X_val: pd.DataFrame, y_val: pd.Series, 
                                      horizon: str) -> Dict:
    """Create residual-based conformal predictor."""
    
    # Get predictions on validation set
    y_pred = regressor.predict(X_val, horizon)
    
    # Calculate residuals
    residuals = y_val.values - y_pred
    
    # Remove NaN residuals
    residuals = residuals[~np.isnan(residuals)]
    
    if len(residuals) == 0:
        logger.warning(f"No valid residuals for {horizon}, using defaults")
        return {
            "ret_p10": -0.02,  # -2% default
            "ret_p50": 0.0,    # 0% default
            "ret_p90": 0.02    # +2% default
        }
    
    # Calculate quantiles of residuals
    q10 = np.quantile(residuals, 0.1)
    q50 = np.quantile(residuals, 0.5)
    q90 = np.quantile(residuals, 0.9)
    
    logger.info(f"Residual quantiles for {horizon}: q10={q10:.4f}, q50={q50:.4f}, q90={q90:.4f}")
    
    return {
        "ret_p10": float(q10),
        "ret_p50": float(q50), 
        "ret_p90": float(q90),
        "residuals": residuals.tolist()  # Store for debugging
    }

def train_symbol_models_enhanced(symbol: str, config: Dict) -> bool:
    """Train enhanced models for a symbol with regression + residual conformal."""
    
    logger.info(f"=== Training enhanced models for {symbol} ===")
    
    try:
        # Sync and load data
        interval = config['data']['interval'] 
        from env_config import get_api_key
        api_key = get_api_key('TWELVE_DATA_API_KEY')
        
        # Load cached data first
        df = load_cached_data(symbol, interval)
        if df is None or len(df) < 200:
            logger.info(f"Syncing fresh data for {symbol}")
            df = sync_symbol(symbol, interval, lookback_days=750, api_key=api_key)
        
        if df is None or len(df) < 200:
            logger.error(f"Insufficient data for {symbol}: {len(df) if df is not None else 0} rows")
            return False
            
        logger.info(f"Loaded {len(df)} bars for {symbol}")
        
        # Build features using standardized function
        features_df = build_features(df)
        
        # Build direction labels (existing)
        horizons = config['labels']['horizons']  # [5, 10, 20]
        direction_labels = make_labels(df, horizons)
        
        # Build return labels (new)
        return_labels = create_return_labels(df, horizons)
        
        logger.info(f"Features: {features_df.shape}, Direction Labels: {direction_labels.shape}, Return Labels: {return_labels.shape}")
        
        # Validate labels
        validate_labels(direction_labels, [f'direction_h{h}' for h in horizons])
        
        # Align all data - ensure all dataframes have the same index
        # Use the intersection of all indices
        common_index = features_df.index.intersection(direction_labels.index).intersection(return_labels.index)
        
        if len(common_index) < 100:
            logger.error(f"Insufficient common data: {len(common_index)} samples")
            return False
        
        # Use the common index for all dataframes
        features_df = features_df.loc[common_index].copy()
        direction_labels = direction_labels.loc[common_index].copy()
        return_labels = return_labels.loc[common_index].copy()
        
        logger.info(f"Aligned dataset: {len(features_df)} samples")
        
        # Time series split for walk-forward validation
        # Use more conservative splits to ensure sufficient training data
        train_size = int(0.7 * len(features_df))  # 70% for training
        val_size = int(0.15 * len(features_df))   # 15% for validation
        
        X_train = features_df.iloc[:train_size]
        X_val = features_df.iloc[train_size:train_size+val_size]
        X_test = features_df.iloc[train_size+val_size:]
        
        y_direction_train = direction_labels.iloc[:train_size]
        y_direction_val = direction_labels.iloc[train_size:train_size+val_size]
        y_direction_test = direction_labels.iloc[train_size+val_size:]
        
        y_return_train = return_labels.iloc[:train_size]
        y_return_val = return_labels.iloc[train_size:train_size+val_size]
        y_return_test = return_labels.iloc[train_size+val_size:]
        
        logger.info(f"Split - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        # Fit and save scaler (per symbol)
        scaler = StandardScaler()
        scaler.fit(X_train)
        
        scaler_path = f"models/checkpoints/feature_scaler_{symbol}.pkl"
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        logger.info(f"Saved scaler: {scaler_path}")
        
        # Scale features
        X_train_scaled = pd.DataFrame(scaler.transform(X_train), index=X_train.index, columns=X_train.columns)
        X_val_scaled = pd.DataFrame(scaler.transform(X_val), index=X_val.index, columns=X_val.columns)
        X_test_scaled = pd.DataFrame(scaler.transform(X_test), index=X_test.index, columns=X_test.columns)
        
        # Train direction models (existing)
        direction_model = LGBMDirectionModel(config.get('model', {}).get('lgbm', {}))
        
        # Train regression models (new)
        regression_model = LGBMRegressionModel(config.get('model', {}).get('lgbm', {}))
        
        # Train models for each horizon
        for h in horizons:
            horizon = f'h{h}'
            logger.info(f"Training models for {horizon}")
            
            # Direction model
            direction_col = f'direction_h{h}'
            if direction_col in y_direction_train.columns:
                direction_model.train_model(
                    X_train_scaled, y_direction_train[direction_col],
                    X_val_scaled, y_direction_val[direction_col],
                    horizon
                )
                
                # Train calibrator
                X_val_arr, y_val_arr = direction_model.prepare_data(X_val_scaled, y_direction_val[direction_col])
                y_pred_prob = direction_model.models[horizon].predict(X_val_arr)
                
                calibrator = CalibratedClassifierCV(method='isotonic', cv=3)
                calibrator.fit(y_pred_prob.reshape(-1, 1), y_val_arr)
                direction_model.calibrators[horizon] = calibrator
                
                logger.info(f"Trained direction model and calibrator for {horizon}")
            
            # Regression model
            return_col = f'return_h{h}'
            if return_col in y_return_train.columns:
                regression_model.train_model(
                    X_train_scaled, y_return_train[return_col],
                    X_val_scaled, y_return_val[return_col],
                    horizon
                )
                
                # Create residual-based conformal predictor
                conformal_data = create_residual_conformal_predictor(
                    regression_model, X_val_scaled, y_return_val[return_col], horizon
                )
                
                # Save conformal predictor
                conformal_path = f"models/checkpoints/{symbol}_{horizon}_conformal.json"
                with open(conformal_path, 'w') as f:
                    json.dump(conformal_data, f, indent=2)
                logger.info(f"Saved conformal predictor: {conformal_path}")
                
                logger.info(f"Trained regression model for {horizon}")
        
        # Save all models
        regression_model.save_models(symbol)
        
        # Save direction models manually
        for h in horizons:
            horizon = f'h{h}'
            if horizon in direction_model.models:
                model_path = f"models/checkpoints/lgbm_{symbol}_{horizon}.txt"
                direction_model.models[horizon].save_model(model_path)
                logger.info(f"Saved direction model: {model_path}")
                
                # Save calibrator if available
                if horizon in direction_model.calibrators:
                    calibrator_path = f"models/checkpoints/{symbol}_{horizon}_calibrator.pkl"
                    with open(calibrator_path, 'wb') as f:
                        pickle.dump(direction_model.calibrators[horizon], f)
                    logger.info(f"Saved calibrator: {calibrator_path}")
        
        # Save feature manifest
        from features import save_feature_manifest
        manifest_path = f"models/checkpoints/feature_manifest_{symbol}.json"
        save_feature_manifest(manifest_path, FEATURES)
        
        logger.info(f"Successfully trained enhanced models for {symbol}")
        return True
        
    except Exception as e:
        logger.error(f"Error training enhanced models for {symbol}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train enhanced models for a symbol')
    parser.add_argument('--symbol', type=str, required=True, help='Symbol to train')
    parser.add_argument('--config', type=str, default='config/settings.yaml', help='Config file path')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config()
    
    # Ensure directories exist
    ensure_dirs(['models/checkpoints', 'models/scalers', 'artifacts'])
    
    # Train models
    success = train_symbol_models_enhanced(args.symbol, config)
    
    if success:
        logger.info(f"✅ Enhanced training completed successfully for {args.symbol}")
    else:
        logger.error(f"❌ Enhanced training failed for {args.symbol}")
        sys.exit(1)

if __name__ == "__main__":
    main()
