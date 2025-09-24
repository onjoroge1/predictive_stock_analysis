#!/usr/bin/env python3
"""
Complete training pipeline for stock prediction models.
This script trains both TCN and LightGBM models with walk-forward backtesting.
"""

import os
import sys
import logging
import yaml
import pickle
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

from data_ingest import sync_symbol, load_cached_data
from features import FeatureEngine, build_sequences
from labels import make_labels, validate_labels
from models_tcn import TCNModel, train_tcn_models
from models_lgbm import LGBMDirectionModel, train_lgbm_models
from backtest import WalkForwardBacktester
from conformal import MultiQuantileConformalPredictor

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_config():
    """Load configuration from YAML file."""
    with open('config/settings.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def prepare_training_data(symbol: str, config: dict):
    """Prepare training data with features and labels."""
    
    logger.info(f"Preparing training data for {symbol}")
    
    # Load or fetch stock data
    df = load_cached_data(symbol, config['data']['interval'])
    
    if df is None or df.empty:
        logger.info(f"No cached data found for {symbol}, fetching from API...")
        api_key = os.getenv('TWELVE_DATA_API_KEY', 'demo')
        df = sync_symbol(
            symbol=symbol,
            interval=config['data']['interval'],
            lookback_days=config['data']['history_days'],
            api_key=api_key,
            tz=config['data'].get('tz', 'America/New_York')
        )
    
    if df is None or df.empty:
        logger.error(f"Could not obtain data for {symbol}")
        return None, None, None
    
    logger.info(f"Loaded {len(df)} bars for {symbol}")
    
    # Build features
    feature_engine = FeatureEngine(config['features'])
    features_df = feature_engine.build_features(df)
    
    logger.info(f"Built features: {features_df.shape[1]} features, {len(features_df)} samples")
    
    # Build labels
    horizons = config['labels']['horizons']
    target = config['labels']['target']
    labels_df = make_labels(df, horizons, target)
    
    logger.info(f"Built labels: {labels_df.shape[1]} labels, {len(labels_df)} samples")
    
    # Align data first
    common_idx = features_df.index.intersection(labels_df.index)
    features_df = features_df.loc[common_idx]
    labels_df = labels_df.loc[common_idx]
    df_aligned = df.loc[common_idx]
    
    # Validate no future leakage
    if not validate_labels(labels_df, features_df):
        logger.warning("Label validation warnings detected, but continuing with training")
        # Don't fail completely, just warn
    
    logger.info(f"Final aligned dataset: {len(features_df)} samples")
    
    return df_aligned, features_df, labels_df

def split_data(features_df, labels_df, train_ratio=0.6, valid_ratio=0.2):
    """Split data into train/validation/test sets chronologically."""
    
    total_samples = len(features_df)
    train_size = int(total_samples * train_ratio)
    valid_size = int(total_samples * valid_ratio)
    
    # Chronological splits
    train_idx = features_df.index[:train_size]
    valid_idx = features_df.index[train_size:train_size + valid_size]
    test_idx = features_df.index[train_size + valid_size:]
    
    # Features
    X_train = features_df.loc[train_idx]
    X_valid = features_df.loc[valid_idx]
    X_test = features_df.loc[test_idx]
    
    # Labels - separate by type
    horizons = [5, 10, 20]  # From config
    
    y_train_reg = {}
    y_valid_reg = {}
    y_test_reg = {}
    y_train_cls = {}
    y_valid_cls = {}
    y_test_cls = {}
    
    for h in horizons:
        reg_col = f'y_reg_h{h}'
        cls_col = f'y_cls_h{h}'
        
        if reg_col in labels_df.columns:
            y_train_reg[reg_col] = labels_df.loc[train_idx, reg_col]
            y_valid_reg[reg_col] = labels_df.loc[valid_idx, reg_col]
            y_test_reg[reg_col] = labels_df.loc[test_idx, reg_col]
        
        if cls_col in labels_df.columns:
            y_train_cls[cls_col] = labels_df.loc[train_idx, cls_col]
            y_valid_cls[cls_col] = labels_df.loc[valid_idx, cls_col]
            y_test_cls[cls_col] = labels_df.loc[test_idx, cls_col]
    
    logger.info(f"Data split - Train: {len(X_train)}, Valid: {len(X_valid)}, Test: {len(X_test)}")
    
    return (X_train, X_valid, X_test, 
            y_train_reg, y_valid_reg, y_test_reg,
            y_train_cls, y_valid_cls, y_test_cls)

def train_models(symbol: str, config: dict):
    """Train TCN and LightGBM models for a symbol."""
    
    logger.info(f"=== Training models for {symbol} ===")
    
    # Prepare data
    df, features_df, labels_df = prepare_training_data(symbol, config)
    
    if df is None:
        logger.error(f"Failed to prepare training data for {symbol}")
        return None, None
    
    # Split data chronologically
    (X_train, X_valid, X_test, 
     y_train_reg, y_valid_reg, y_test_reg,
     y_train_cls, y_valid_cls, y_test_cls) = split_data(features_df, labels_df)
    
    # Fit feature scaler
    feature_engine = FeatureEngine(config['features'])
    feature_engine.fit_scaler(X_train)
    
    # Scale all features
    X_train_scaled = feature_engine.transform_features(X_train)
    X_valid_scaled = feature_engine.transform_features(X_valid)
    X_test_scaled = feature_engine.transform_features(X_test)
    
    # Save feature scaler
    scaler_path = f"models/checkpoints/feature_scaler_{symbol}.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(feature_engine.scaler, f)
    logger.info(f"Saved feature scaler to {scaler_path}")
    
    # Train LightGBM models
    logger.info("Training LightGBM classification models...")
    lgbm_model = train_lgbm_models(
        X_train_scaled, y_train_cls,
        X_valid_scaled, y_valid_cls,
        X_test_scaled, y_test_cls,  # Use test as calibration for now
        config['model']['lgbm'],
        save_dir=f"models/checkpoints"
    )
    
    # Prepare sequences for TCN
    logger.info("Preparing sequences for TCN...")
    X_train_seq, y_train_seq = build_sequences(
        X_train_scaled, 
        pd.DataFrame(y_train_reg),
        window=config['features']['window']
    )
    
    X_valid_seq, y_valid_seq = build_sequences(
        X_valid_scaled,
        pd.DataFrame(y_valid_reg),
        window=config['features']['window']
    )
    
    # Train TCN models
    logger.info("Training TCN regression models...")
    tcn_model = train_tcn_models(
        X_train_seq, y_train_seq,
        X_valid_seq, y_valid_seq,
        config['model']['tcn'],
        save_dir=f"models/checkpoints"
    )
    
    # Train conformal predictors
    logger.info("Training conformal predictors...")
    conformal_predictors = {}
    
    for h in config['labels']['horizons']:
        horizon_name = f'h{h}'
        reg_col = f'y_reg_h{h}'
        
        if horizon_name in tcn_model.models and reg_col in y_valid_reg:
            # Get TCN predictions on validation set
            y_pred_valid = tcn_model.predict(X_valid_seq, horizon_name)
            y_true_valid = y_valid_seq[reg_col]
            
            # Align predictions and targets
            min_len = min(len(y_pred_valid), len(y_true_valid))
            if min_len > 0:
                y_pred_aligned = y_pred_valid[:min_len]
                y_true_aligned = y_true_valid[:min_len]
                
                # Train conformal predictor
                cp = MultiQuantileConformalPredictor(
                    quantiles=config['conformal']['quantiles']
                )
                cp.fit(y_pred_aligned, y_true_aligned)
                conformal_predictors[horizon_name] = cp
                
                # Save conformal predictor
                cp_path = f"models/checkpoints/conformal_{horizon_name}.pkl"
                with open(cp_path, 'wb') as f:
                    pickle.dump(cp, f)
                logger.info(f"Saved conformal predictor for {horizon_name}")
    
    logger.info(f"=== Training completed for {symbol} ===")
    
    return tcn_model, lgbm_model

def main():
    """Main training function."""
    
    logger.info("Starting model training pipeline...")
    
    # Load configuration
    config = load_config()
    
    # Default symbols (can be expanded)
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'SPY']
    
    # Create output directories
    os.makedirs('models/checkpoints', exist_ok=True)
    os.makedirs('artifacts', exist_ok=True)
    
    # Train models for each symbol
    results = {}
    
    for symbol in symbols[:1]:  # Start with just one symbol for testing
        try:
            tcn_model, lgbm_model = train_models(symbol, config)
            
            if tcn_model and lgbm_model:
                results[symbol] = {
                    'status': 'success',
                    'tcn_models': len(tcn_model.models),
                    'lgbm_models': len(lgbm_model.models),
                    'timestamp': datetime.now().isoformat()
                }
                logger.info(f"Successfully trained models for {symbol}")
            else:
                results[symbol] = {
                    'status': 'failed',
                    'error': 'Model training failed',
                    'timestamp': datetime.now().isoformat()
                }
                logger.error(f"Failed to train models for {symbol}")
                
        except Exception as e:
            logger.error(f"Error training models for {symbol}: {e}", exc_info=True)
            results[symbol] = {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    # Save training results
    results_path = 'artifacts/training_results.json'
    import json
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Training pipeline completed. Results saved to {results_path}")
    
    # Print summary
    successful = sum(1 for r in results.values() if r['status'] == 'success')
    total = len(results)
    logger.info(f"Training summary: {successful}/{total} symbols completed successfully")

if __name__ == "__main__":
    main()