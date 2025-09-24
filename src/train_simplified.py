#!/usr/bin/env python3
"""
Simplified production training to get per-symbol models working immediately.
"""

import argparse
import logging
import os
import sys
import pandas as pd
import numpy as np
import yaml
import pickle
import json
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Add src to path
sys.path.append('src')

from conformal import MultiQuantileConformalPredictor

from data_ingest import load_cached_data
from models_lgbm import LGBMDirectionModel
from utils import setup_logging
from features import FEATURES, save_feature_manifest, FeatureEngine
from labels import make_labels

logger = setup_logging()

def create_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create basic technical features that work reliably."""
    
    features = pd.DataFrame(index=df.index)
    
    # Price-based features
    features['returns_1d'] = df['close'].pct_change()
    features['returns_3d'] = df['close'].pct_change(3)
    features['returns_5d'] = df['close'].pct_change(5)
    features['returns_10d'] = df['close'].pct_change(10)
    features['returns_20d'] = df['close'].pct_change(20)
    
    # Volume features
    features['volume_norm'] = df['volume'] / df['volume'].rolling(20).mean()
    features['volume_change'] = df['volume'].pct_change()
    
    # Technical indicators
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    features['rsi'] = 100 - (100 / (1 + rs))
    
    # Moving averages
    features['ma_ratio_5'] = df['close'] / df['close'].rolling(5).mean()
    features['ma_ratio_10'] = df['close'] / df['close'].rolling(10).mean()
    features['ma_ratio_20'] = df['close'] / df['close'].rolling(20).mean()
    features['ma_ratio_50'] = df['close'] / df['close'].rolling(50).mean()
    
    # Volatility
    features['vol_10d'] = features['returns_1d'].rolling(10).std()
    features['vol_20d'] = features['returns_1d'].rolling(20).std()
    
    # Price position in range
    high_20 = df['high'].rolling(20).max()
    low_20 = df['low'].rolling(20).min()
    features['price_position'] = (df['close'] - low_20) / (high_20 - low_20)
    
    # ATR
    high_low = df['high'] - df['low']
    high_close = abs(df['high'] - df['close'].shift(1))
    low_close = abs(df['low'] - df['close'].shift(1))
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    features['atr'] = true_range.rolling(14).mean() / df['close']
    
    # Linear regression slopes
    for window in [10, 20]:
        x = np.arange(window)
        slopes = []
        for i in range(len(df)):
            if i < window - 1:
                slopes.append(np.nan)
            else:
                y = df['close'].iloc[i-window+1:i+1].values
                if len(y) == window:
                    slope = np.polyfit(x, y, 1)[0] / y[-1]  # Normalized slope
                    slopes.append(slope)
                else:
                    slopes.append(np.nan)
        features[f'slope_{window}d'] = slopes
    
    # VWAP deviation
    vwap = (df['close'] * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
    features['vwap_dev'] = (df['close'] - vwap) / vwap
    
    # Forward fill and drop NaN
    features = features.fillna(method='ffill').dropna()
    
    logger.info(f"Generated {features.shape[1]} basic features for {len(features)} samples")
    
    return features

def create_direction_labels(df: pd.DataFrame, horizons: list) -> pd.DataFrame:
    """Create direction labels for classification."""
    
    labels = pd.DataFrame(index=df.index)
    
    for h in horizons:
        # Direction: 1 if price goes up in h periods, 0 otherwise
        future_price = df['close'].shift(-h)
        current_price = df['close']
        labels[f'direction_h{h}'] = (future_price > current_price).astype(int)
    
    # Drop rows where we can't compute future labels
    max_h = max(horizons)
    labels = labels.iloc[:-max_h]
    
    logger.info(f"Generated direction labels for horizons {horizons}, {len(labels)} samples")
    
    return labels

def train_symbol_models(symbol: str, config: dict) -> bool:
    """Train individual models for a symbol."""
    
    logger.info(f"=== Training {symbol} ===")
    
    try:
        # Load cached data
        df = load_cached_data(symbol, '1day')
        
        if df is None or len(df) < 100:
            logger.error(f"Insufficient data for {symbol}: {len(df) if df is not None else 0} rows")
            return False
            
        logger.info(f"Loaded {len(df)} bars for {symbol}")
        
        # Create features using FeatureEngine for exact alignment with serving
        feature_config = {'window': 128}  # Use same config as serving
        feature_engine = FeatureEngine(feature_config)
        features_df = feature_engine.build_features(df)
        
        horizons = [5, 10, 20]
        # Use proper return-based labels from labels.py
        labels_df = make_labels(df, horizons, mode="future_return")
        
        # Rename to match expected format (y_cls_h5 -> direction_h5)
        label_mapping = {}
        for h in horizons:
            label_mapping[f'y_cls_h{h}'] = f'direction_h{h}'
            label_mapping[f'y_reg_h{h}'] = f'return_h{h}'
        
        labels_df = labels_df.rename(columns=label_mapping)
        
        logger.info(f"Features: {features_df.shape}, Labels: {labels_df.shape}")
        
        # Align features and labels
        min_len = min(len(features_df), len(labels_df))
        features_df = features_df.iloc[:min_len].copy()
        labels_df = labels_df.iloc[:min_len].copy()
        
        logger.info(f"Aligned dataset: {len(features_df)} samples, {features_df.shape[1]} features")
        
        # Time series split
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
        
        os.makedirs("models/scalers", exist_ok=True)
        scaler_path = f"models/scalers/{symbol}_1day_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        logger.info(f"Saved scaler: {scaler_path}")
        
        # Save feature manifest for training/serving alignment
        manifest_path = f"models/scalers/{symbol}_1day_features.pkl"
        save_feature_manifest(manifest_path, FEATURES)
        logger.info(f"Saved feature manifest: {manifest_path}")
        
        # Scale features
        X_train_scaled = scaler.transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        # Train models per horizon
        models_trained = 0
        model_metrics = {}
        
        for horizon in horizons:
            h_str = f"h{horizon}"
            direction_col = f"direction_{h_str}"
            
            logger.info(f"Training {symbol} {h_str} model...")
            
            # Initialize and train model
            model = LGBMDirectionModel(config)
            
            # Convert scaled arrays back to DataFrames for LightGBM
            X_train_scaled_df = pd.DataFrame(X_train_scaled, index=X_train.index, columns=X_train.columns)
            X_val_scaled_df = pd.DataFrame(X_val_scaled, index=X_val.index, columns=X_val.columns)
            
            lgb_booster = model.train_model(
                X_train_scaled_df, y_train[direction_col],
                X_val_scaled_df, y_val[direction_col],
                h_str
            )
            
            # Store the trained model
            model.models[h_str] = lgb_booster
            
            # Calibrate probabilities using validation set (out-of-fold)
            logger.info(f"Calibrating {symbol} {h_str} probabilities...")
            model.calibrate_probabilities(
                X_val_scaled_df, y_val[direction_col],
                h_str, method='isotonic'
            )
            
            # Fit conformal predictor for uncertainty bands (p10/p50/p90)
            logger.info(f"Fitting conformal predictor for {symbol} {h_str}...")
            conformal_predictor = MultiQuantileConformalPredictor(quantile_levels=[0.1, 0.5, 0.9])
            
            # Get validation predictions for conformal fitting
            X_val_arr, y_val_arr = model.prepare_data(X_val_scaled_df, y_val[direction_col])
            val_predictions = lgb_booster.predict(X_val_arr, num_iteration=lgb_booster.best_iteration)
            
            # Convert binary labels to continuous for conformal prediction  
            # (using probabilities as continuous targets)
            conformal_predictor.fit(y_val_arr.astype(float), val_predictions, h_str)
            
            # Evaluate on test set (use scaled test data)
            X_test_scaled_df = pd.DataFrame(X_test_scaled, index=X_test.index, columns=X_test.columns)
            X_test_arr, y_test_arr = model.prepare_data(X_test_scaled_df, y_test[direction_col])
            test_pred = lgb_booster.predict(X_test_arr)
            test_pred_binary = (test_pred > 0.5).astype(int)
            test_acc = accuracy_score(y_test_arr, test_pred_binary)
            
            # Save per-symbol model (following production spec)
            os.makedirs("models/checkpoints", exist_ok=True)
            model_path = f"models/checkpoints/lgbm_{symbol}_{h_str}.txt"
            lgb_booster.save_model(model_path)
            
            # Save calibrator alongside model file for easy inference loading
            calib_path = f"models/checkpoints/{symbol}_{h_str}_calibrator.pkl"
            with open(calib_path, 'wb') as f:
                pickle.dump(model.calibrators[h_str], f)
            
            # Save conformal predictor for uncertainty bands
            conformal_path = f"models/checkpoints/{symbol}_{h_str}_conformal.pkl"
            with open(conformal_path, 'wb') as f:
                pickle.dump(conformal_predictor, f)
            
            logger.info(f"✅ {symbol} {h_str} - Accuracy: {test_acc:.4f} - Saved: {model_path}")
            
            models_trained += 1
            model_metrics[h_str] = {
                "accuracy": test_acc,
                "model_path": model_path
            }
        
        # Save manifest
        manifest = {
            "symbol": symbol,
            "timestamp": pd.Timestamp.now().isoformat(),
            "interval": "1day", 
            "data_rows": len(df),
            "features": features_df.shape[1],
            "samples": len(features_df),
            "scaler_path": scaler_path,
            "models": model_metrics,
            "horizons": horizons
        }
        
        os.makedirs("artifacts", exist_ok=True)
        manifest_path = f"artifacts/{symbol}_1day_manifest.json"
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info(f"🎯 {symbol} complete: {models_trained}/{len(horizons)} models trained")
        return models_trained == len(horizons)
        
    except Exception as e:
        logger.error(f"Error training {symbol}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train per-symbol models (simplified)')
    parser.add_argument('--symbols', required=True, 
                       help='Comma-separated symbols (e.g., AAPL,MSFT,UBER,GOOGL,TSLA)')
    
    args = parser.parse_args()
    symbols = [s.strip() for s in args.symbols.split(',')]
    
    logger.info("🚀 Starting simplified per-symbol training...")
    logger.info(f"Symbols: {symbols}")
    
    # Load config
    with open('config/settings.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Train each symbol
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
        "interval": "1day",
        "symbols_trained": successful,
        "symbols_total": len(symbols),
        "results": results
    }
    
    with open("artifacts/training_manifest.json", 'w') as f:
        json.dump(overall_manifest, f, indent=2)
    
    if successful == len(symbols):
        logger.info("🎉 All symbols trained successfully!")
        logger.info("📁 Models saved as: models/checkpoints/lgbm_{SYMBOL}_h{5,10,20}.txt")
        logger.info("📁 Scalers saved as: models/scalers/{SYMBOL}_1day_scaler.pkl")
    else:
        logger.warning(f"⚠️ Only {successful}/{len(symbols)} symbols completed")
    
    return successful == len(symbols)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)