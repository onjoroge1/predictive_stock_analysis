#!/usr/bin/env python3
"""
Production training pipeline for per-symbol models.
Follows the specification for individual LightGBM models per symbol/horizon.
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

# Add src to path
sys.path.append('src')

from data_ingest import sync_symbol, load_cached_data
from features import FeatureEngine
from labels import make_labels, validate_labels
from models_lgbm import LGBMDirectionModel
from utils import setup_logging, ensure_dirs

logger = setup_logging()

def load_config() -> Dict:
    """Load configuration from YAML file."""
    with open('config/settings.yaml', 'r') as f:
        return yaml.safe_load(f)

def train_symbol_models(symbol: str, config: Dict) -> bool:
    """Train individual models for a symbol across all horizons."""
    
    logger.info(f"=== Training models for {symbol} ===")
    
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
        
        # Build features using FeatureEngine
        feature_engine = FeatureEngine(config)
        features_df = feature_engine.build_features(df)
        
        # Build labels
        horizons = config['labels']['horizons']  # [5, 10, 20]
        labels_df = make_labels(df, horizons)
        
        logger.info(f"Features: {features_df.shape}, Labels: {labels_df.shape}")
        
        # Validate labels
        validate_labels(labels_df, [f'direction_h{h}' for h in horizons])
        
        # Align features and labels
        min_len = min(len(features_df), len(labels_df))
        features_df = features_df.iloc[:min_len].copy()
        labels_df = labels_df.iloc[:min_len].copy()
        
        logger.info(f"Aligned dataset: {len(features_df)} samples")
        
        # Time series split for walk-forward validation
        n_splits = 3
        train_size = int(0.6 * len(features_df))
        val_size = int(0.2 * len(features_df))
        
        X_train = features_df.iloc[:train_size]
        X_val = features_df.iloc[train_size:train_size+val_size]
        X_test = features_df.iloc[train_size+val_size:]
        
        y_train = labels_df.iloc[:train_size]
        y_val = labels_df.iloc[train_size:train_size+val_size]
        y_test = labels_df.iloc[train_size+val_size:]
        
        logger.info(f"Split - Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        # Fit and save scaler (per symbol)
        scaler = StandardScaler()
        scaler.fit(X_train)
        
        scaler_path = f"models/scalers/{symbol}_1day_scaler.pkl"
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        logger.info(f"Saved scaler: {scaler_path}")
        
        # Scale features
        X_train_scaled = scaler.transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        # Train individual models per horizon
        models_trained = 0
        model_metrics = {}
        
        for horizon in horizons:
            h_str = f"h{horizon}"
            direction_col = f"direction_{h_str}"
            
            if direction_col not in y_train.columns:
                logger.warning(f"No {direction_col} column found for {symbol}")
                continue
                
            logger.info(f"Training {symbol} {h_str} model...")
            
            # Initialize model
            model = LGBMDirectionModel()
            
            # Train model
            model.fit(
                X_train_scaled, y_train[direction_col],
                X_val_scaled, y_val[direction_col]
            )
            
            # Evaluate on test set
            test_pred = model.predict_proba(X_test_scaled)
            test_acc = model.score(X_test_scaled, y_test[direction_col])
            
            # Save per-symbol model 
            model_path = f"models/checkpoints/lgbm_{symbol}_{h_str}.txt"
            model.save(model_path)
            
            logger.info(f"Saved {symbol} {h_str} model - Test accuracy: {test_acc:.4f}")
            
            models_trained += 1
            model_metrics[h_str] = {
                "accuracy": test_acc,
                "model_path": model_path
            }
        
        # Save training manifest
        manifest = {
            "symbol": symbol,
            "timestamp": pd.Timestamp.now().isoformat(),
            "interval": interval,
            "data_rows": len(df),
            "features": features_df.shape[1], 
            "samples": len(features_df),
            "scaler_path": scaler_path,
            "models": model_metrics,
            "horizons": horizons
        }
        
        manifest_path = f"artifacts/{symbol}_1day_manifest.json"
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        import json
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"Training complete for {symbol}: {models_trained}/{len(horizons)} models")
        return models_trained == len(horizons)
        
    except Exception as e:
        logger.error(f"Error training {symbol}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train per-symbol models')
    parser.add_argument('--symbols', required=True, 
                       help='Comma-separated symbols (e.g., AAPL,MSFT,UBER,GOOGL,TSLA)')
    parser.add_argument('--interval', default='1day', help='Data interval')
    
    args = parser.parse_args()
    
    # Parse symbols
    symbols = [s.strip() for s in args.symbols.split(',')]
    
    logger.info("Starting per-symbol training pipeline...")
    logger.info(f"Symbols: {symbols}")
    logger.info(f"Interval: {args.interval}")
    
    # Load config and ensure directories
    config = load_config()
    ensure_dirs()
    
    # Create additional directories
    os.makedirs("models/scalers", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)
    
    # Train models for each symbol
    results = {}
    for i, symbol in enumerate(symbols, 1):
        logger.info(f"\n[{i}/{len(symbols)}] Processing {symbol}")
        results[symbol] = train_symbol_models(symbol, config)
    
    # Summary
    successful = sum(results.values())
    logger.info(f"\n=== TRAINING SUMMARY ===")
    logger.info(f"Completed: {successful}/{len(symbols)} symbols")
    
    for symbol, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        logger.info(f"{symbol}: {status}")
    
    # Save overall manifest
    overall_manifest = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "interval": args.interval,
        "symbols_trained": successful,
        "symbols_total": len(symbols),
        "results": results
    }
    
    with open("artifacts/training_manifest.json", 'w') as f:
        json.dump(overall_manifest, f, indent=2)
    
    if successful == len(symbols):
        logger.info("🎉 All symbols trained successfully!")
    else:
        logger.warning(f"⚠️ Only {successful}/{len(symbols)} symbols completed")
    
    return successful == len(symbols)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)