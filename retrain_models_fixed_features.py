#!/usr/bin/env python3
"""
Retrain models with the fixed feature set (28 features).
"""

import sys
import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

from data_ingest import load_cached_data
from features import build_features, FEATURES
from models_lgbm import LGBMDirectionModel
from env_config import get_api_key

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def retrain_symbol_models(symbol: str):
    """Retrain models for a single symbol with fixed features."""
    logger.info(f"🔄 Retraining models for {symbol}...")
    
    try:
        # Load data
        df = load_cached_data(symbol, '1day')
        if df is None or df.empty:
            logger.error(f"No data found for {symbol}")
            return False
        
        logger.info(f"Loaded {len(df)} rows for {symbol}")
        
        # Build features
        features_df = build_features(df)
        if features_df.empty:
            logger.error(f"No features built for {symbol}")
            return False
        
        logger.info(f"Built {len(features_df.columns)} features for {symbol}")
        logger.info(f"Features: {list(features_df.columns)}")
        
        # Create labels (simple binary: up/down)
        df['label'] = (df['close'].shift(-1) > df['close']).astype(int)
        
        # Align features and labels
        common_index = features_df.index.intersection(df.index)
        features_aligned = features_df.loc[common_index]
        labels_aligned = df.loc[common_index, 'label']
        
        # Remove NaN labels
        valid_mask = ~labels_aligned.isna()
        X = features_aligned[valid_mask]
        y = labels_aligned[valid_mask]
        
        if len(X) < 100:
            logger.error(f"Insufficient data for {symbol}: {len(X)} samples")
            return False
        
        logger.info(f"Training data: {len(X)} samples, {len(X.columns)} features")
        
        # Split data (simple train/test split)
        train_size = int(len(X) * 0.8)
        X_train = X.iloc[:train_size]
        y_train = y.iloc[:train_size]
        X_valid = X.iloc[train_size:]
        y_valid = y.iloc[train_size:]
        
        # Train models for each horizon
        horizons = ['h5', 'h10', 'h20']
        
        # Load config
        import yaml
        with open('config/settings.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        lgbm_model = LGBMDirectionModel(config['model']['lgbm'])
        
        for horizon in horizons:
            logger.info(f"Training {symbol} {horizon}...")
            
            # Train model
            lgbm_model.train_model(X_train, y_train, X_valid, y_valid, horizon)
            
            # Calibrate probabilities
            lgbm_model.calibrate_probabilities(X_valid, y_valid, horizon)
            
            logger.info(f"✅ Trained {symbol} {horizon}")
        
        # Save feature scaler
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaler.fit(features_df)
        
        scaler_path = Path(f"models/checkpoints/feature_scaler_{symbol}.pkl")
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        
        import joblib
        joblib.dump(scaler, scaler_path)
        logger.info(f"✅ Saved scaler for {symbol}")
        
        # Also save feature names for reference
        feature_names_path = Path(f"models/checkpoints/feature_names_{symbol}.pkl")
        joblib.dump(list(features_df.columns), feature_names_path)
        
        # Save feature manifest
        manifest_path = Path(f"models/checkpoints/feature_manifest_{symbol}.json")
        import json
        with open(manifest_path, 'w') as f:
            json.dump({"features": list(features_df.columns)}, f)
        logger.info(f"✅ Saved feature manifest for {symbol}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error training {symbol}: {e}")
        return False

def main():
    """Retrain models for all symbols."""
    logger.info("🚀 Retraining models with fixed feature set")
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA']
    
    for symbol in symbols:
        success = retrain_symbol_models(symbol)
        if success:
            logger.info(f"✅ {symbol} retrained successfully")
        else:
            logger.error(f"❌ {symbol} retraining failed")
    
    logger.info("🎉 Model retraining completed!")

if __name__ == '__main__':
    main()
