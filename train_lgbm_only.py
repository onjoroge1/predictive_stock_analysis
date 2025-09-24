#!/usr/bin/env python3
"""
Quick LightGBM-only training script for remaining symbols
"""
import argparse
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import logging
from pathlib import Path

from src.utils import setup_logging, load_config, ensure_dirs
from src.data_ingest import sync_symbol, load_cached_data
from src.features import build_features
from src.labels import build_labels, validate_labels
from src.models_lgbm import train_lightgbm_models
from src.models_tcn import train_tcn_models

logger = setup_logging()

def train_symbol_lgbm(symbol: str, config: Dict) -> bool:
    """Train LightGBM models for a single symbol"""
    try:
        logger.info(f"=== Training LightGBM for {symbol} ===")
        
        # Get data
        interval = config['data']['interval']
        lookback_days = config['data'].get('lookback_days', 750)
        
        # Sync and load data
        logger.info(f"Syncing data for {symbol}")
        sync_symbol(symbol, interval, max_requests=50)
        
        df = load_cached_data(symbol, interval)
        if df is None or len(df) < 100:
            logger.error(f"Insufficient data for {symbol}: {len(df) if df is not None else 0} rows")
            return False
            
        logger.info(f"Loaded {len(df)} bars for {symbol}")
        
        # Build features
        logger.info("Building features...")
        X, feature_names = build_features(df)
        logger.info(f"Built features: {len(feature_names)} features, {len(X)} samples")
        
        # Build labels
        logger.info("Building labels...")
        horizons = config['models']['horizons']
        y, label_names = build_labels(df, horizons=horizons)
        logger.info(f"Built labels: {len(label_names)} labels, {len(y)} samples")
        
        # Validate labels
        validate_labels(y, label_names)
        
        # Align features and labels
        min_len = min(len(X), len(y))
        X = X.iloc[:min_len].copy()
        y = y.iloc[:min_len].copy()
        logger.info(f"Final aligned dataset: {len(X)} samples")
        
        # Train/validation split
        train_size = int(0.6 * len(X))
        val_size = int(0.2 * len(X))
        
        X_train = X.iloc[:train_size]
        X_val = X.iloc[train_size:train_size+val_size]
        X_test = X.iloc[train_size+val_size:]
        
        y_train = y.iloc[:train_size] 
        y_val = y.iloc[train_size:train_size+val_size]
        y_test = y.iloc[train_size+val_size:]
        
        logger.info(f"Data split - Train: {len(X_train)}, Valid: {len(X_val)}, Test: {len(X_test)}")
        
        # Train LightGBM models
        logger.info("Training LightGBM classification models...")
        lgbm_model = train_lightgbm_models(
            X_train, y_train,
            X_val, y_val,
            horizons=horizons,
            symbol=symbol
        )
        
        logger.info(f"Successfully trained LightGBM models for {symbol}")
        return True
        
    except Exception as e:
        logger.error(f"Error training models for {symbol}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Train LightGBM models only')
    parser.add_argument('--symbols', nargs='+', default=['MSFT', 'UBER', 'GOOGL', 'TSLA'],
                       help='Symbols to train')
    args = parser.parse_args()
    
    logger.info("Starting LightGBM training pipeline...")
    
    # Load config
    config = load_config()
    ensure_dirs()
    
    # Train models for each symbol
    results = {}
    for symbol in args.symbols:
        results[symbol] = train_symbol_lgbm(symbol, config)
    
    # Summary
    successful = sum(results.values())
    logger.info(f"Training completed: {successful}/{len(args.symbols)} symbols")
    
    for symbol, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        logger.info(f"{symbol}: {status}")

if __name__ == "__main__":
    main()