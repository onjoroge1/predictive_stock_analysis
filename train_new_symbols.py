#!/usr/bin/env python3
"""
Train models for new symbols with real data.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, 'src')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(symbol):
    """Load data for a symbol."""
    try:
        df = pd.read_parquet(f'data/raw/{symbol}_1day.parquet')
        logger.info(f"Loaded {len(df)} rows for {symbol}")
        return df
    except Exception as e:
        logger.error(f"Error loading data for {symbol}: {e}")
        return None

def build_features(df):
    """Build features for the data."""
    try:
        # Simple feature engineering
        df = df.copy()
        df['returns_1d'] = df['close'].pct_change()
        df['returns_5d'] = df['close'].pct_change(5)
        df['returns_10d'] = df['close'].pct_change(10)
        df['returns_20d'] = df['close'].pct_change(20)
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Moving averages
        df['ma_20'] = df['close'].rolling(window=20).mean()
        df['ma_50'] = df['close'].rolling(window=50).mean()
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # Volume features
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        
        # Price features
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        
        # Drop NaN values
        df = df.dropna()
        
        logger.info(f"Built {len(df.columns)} features")
        return df
        
    except Exception as e:
        logger.error(f"Error building features: {e}")
        return None

def create_labels(df, horizons=[5, 10, 20]):
    """Create labels for different horizons."""
    try:
        labels = pd.DataFrame(index=df.index)
        
        for horizon in horizons:
            # Future return
            future_close = df['close'].shift(-horizon)
            labels[f'return_h{horizon}'] = (future_close / df['close']) - 1
            
            # Direction (1 for up, 0 for down)
            labels[f'direction_h{horizon}'] = (labels[f'return_h{horizon}'] > 0).astype(int)
        
        # Drop rows with NaN labels
        labels = labels.dropna()
        
        logger.info(f"Created labels for horizons {horizons}")
        return labels
        
    except Exception as e:
        logger.error(f"Error creating labels: {e}")
        return None

def train_lightgbm_model(X, y, symbol, horizon):
    """Train a LightGBM model."""
    try:
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score, classification_report
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Create LightGBM dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        
        # Parameters
        params = {
            'objective': 'binary',
            'metric': 'binary_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        
        # Train model
        model = lgb.train(
            params,
            train_data,
            num_boost_round=100,
            valid_sets=[train_data],
            callbacks=[lgb.early_stopping(10), lgb.log_evaluation(0)]
        )
        
        # Evaluate
        y_pred = model.predict(X_test)
        y_pred_binary = (y_pred > 0.5).astype(int)
        accuracy = accuracy_score(y_test, y_pred_binary)
        
        logger.info(f"Model accuracy for {symbol} h{horizon}: {accuracy:.3f}")
        
        return model
        
    except Exception as e:
        logger.error(f"Error training LightGBM model: {e}")
        return None

def save_model(model, symbol, horizon):
    """Save the trained model."""
    try:
        model_dir = Path('models/checkpoints')
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = model_dir / f'lgbm_{symbol}_h{horizon}.txt'
        model.save_model(str(model_path))
        
        logger.info(f"Saved model to {model_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving model: {e}")
        return False

def train_symbol(symbol):
    """Train models for a single symbol."""
    logger.info(f"Training models for {symbol}")
    
    # Load data
    df = load_data(symbol)
    if df is None:
        return False
    
    # Build features
    df = build_features(df)
    if df is None:
        return False
    
    # Create labels
    labels = create_labels(df)
    if labels is None:
        return False
    
    # Align features and labels
    common_idx = df.index.intersection(labels.index)
    df = df.loc[common_idx]
    labels = labels.loc[common_idx]
    
    if len(df) < 100:
        logger.error(f"Insufficient data for {symbol}: {len(df)} rows")
        return False
    
    # Select feature columns
    feature_cols = [col for col in df.columns if col not in ['date', 'open', 'high', 'low', 'close', 'volume']]
    X = df[feature_cols]
    
    # Train models for each horizon
    horizons = [5, 10, 20]
    success_count = 0
    
    for horizon in horizons:
        y = labels[f'direction_h{horizon}']
        
        # Skip if not enough data
        if len(y) < 50:
            logger.warning(f"Not enough data for {symbol} h{horizon}: {len(y)} rows")
            continue
        
        model = train_lightgbm_model(X, y, symbol, horizon)
        if model is not None:
            if save_model(model, symbol, horizon):
                success_count += 1
    
    logger.info(f"Trained {success_count}/{len(horizons)} models for {symbol}")
    return success_count > 0

def main():
    """Main function."""
    logger.info("Starting model training for new symbols")
    
    symbols = ['NVDA', 'AMZN', 'META']
    success_count = 0
    
    for symbol in symbols:
        logger.info(f"Processing {symbol}...")
        if train_symbol(symbol):
            success_count += 1
            logger.info(f"✅ Successfully trained models for {symbol}")
        else:
            logger.error(f"❌ Failed to train models for {symbol}")
    
    logger.info(f"Training completed: {success_count}/{len(symbols)} symbols successful")
    
    if success_count > 0:
        logger.info("Next steps:")
        logger.info("1. Run: python validate_data.py")
        logger.info("2. Test dashboard: streamlit run app.py")

if __name__ == '__main__':
    main()
