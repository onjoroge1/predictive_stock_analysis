#!/usr/bin/env python3
"""
Complete training script that generates all required model components:
- LightGBM models
- Calibrators
- Conformal predictors  
- Feature scalers
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss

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
    """Build comprehensive features."""
    try:
        df = df.copy()
        
        # Returns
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
        
        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Moving averages
        df['ma_5'] = df['close'].rolling(window=5).mean()
        df['ma_10'] = df['close'].rolling(window=10).mean()
        df['ma_20'] = df['close'].rolling(window=20).mean()
        df['ma_50'] = df['close'].rolling(window=50).mean()
        
        # Volume features
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        df['volume_price_trend'] = df['volume'] * df['returns_1d']
        
        # Price features
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        df['price_position'] = (df['close'] - df['low']) / (df['high'] - df['low'])
        
        # Volatility
        df['volatility_5d'] = df['returns_1d'].rolling(window=5).std()
        df['volatility_20d'] = df['returns_1d'].rolling(window=20).std()
        
        # Trend features
        df['trend_5d'] = (df['close'] - df['close'].shift(5)) / df['close'].shift(5)
        df['trend_20d'] = (df['close'] - df['close'].shift(20)) / df['close'].shift(20)
        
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
    """Train a LightGBM model with proper validation."""
    try:
        # Time series split (use last 20% for validation)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Create LightGBM dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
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
            num_boost_round=200,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)]
        )
        
        # Evaluate
        y_pred = model.predict(X_val)
        y_pred_binary = (y_pred > 0.5).astype(int)
        accuracy = accuracy_score(y_val, y_pred_binary)
        
        logger.info(f"Model accuracy for {symbol} h{horizon}: {accuracy:.3f}")
        
        return model, X_train, y_train, X_val, y_val
        
    except Exception as e:
        logger.error(f"Error training LightGBM model: {e}")
        return None, None, None, None, None

def create_calibrator(model, X_val, y_val, symbol, horizon):
    """Create probability calibrator."""
    try:
        # Get predictions on validation set
        y_pred_proba = model.predict(X_val)
        
        # Create isotonic calibrator
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(y_pred_proba, y_val)
        
        logger.info(f"Created calibrator for {symbol} h{horizon}")
        return calibrator
        
    except Exception as e:
        logger.error(f"Error creating calibrator: {e}")
        return None

def create_conformal_predictor(model, X_val, y_val, symbol, horizon):
    """Create conformal predictor for uncertainty quantification."""
    try:
        # Get predictions
        y_pred_proba = model.predict(X_val)
        
        # Simple conformal predictor (using prediction intervals)
        residuals = np.abs(y_pred_proba - y_val)
        alpha = 0.1  # 90% confidence
        quantile = np.quantile(residuals, 1 - alpha)
        
        conformal_data = {
            'quantile': quantile,
            'alpha': alpha,
            'residuals': residuals
        }
        
        logger.info(f"Created conformal predictor for {symbol} h{horizon}")
        return conformal_data
        
    except Exception as e:
        logger.error(f"Error creating conformal predictor: {e}")
        return None

def create_feature_scaler(X_train, symbol):
    """Create feature scaler."""
    try:
        scaler = StandardScaler()
        scaler.fit(X_train)
        
        logger.info(f"Created feature scaler for {symbol}")
        return scaler
        
    except Exception as e:
        logger.error(f"Error creating feature scaler: {e}")
        return None

def save_models(model, calibrator, conformal, scaler, symbol, horizon):
    """Save all model components."""
    try:
        model_dir = Path('models/checkpoints')
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save LightGBM model
        model_path = model_dir / f'lgbm_{symbol}_h{horizon}.txt'
        model.save_model(str(model_path))
        
        # Save calibrator
        calibrator_path = model_dir / f'{symbol}_h{horizon}_calibrator.pkl'
        with open(calibrator_path, 'wb') as f:
            pickle.dump(calibrator, f)
        
        # Save conformal predictor
        conformal_path = model_dir / f'{symbol}_h{horizon}_conformal.pkl'
        with open(conformal_path, 'wb') as f:
            pickle.dump(conformal, f)
        
        # Save scaler (only once per symbol)
        if horizon == 5:  # Only save scaler once per symbol
            scaler_path = model_dir / f'feature_scaler_{symbol}.pkl'
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
        
        logger.info(f"Saved all components for {symbol} h{horizon}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving models: {e}")
        return False

def train_symbol(symbol):
    """Train complete model suite for a single symbol."""
    logger.info(f"Training complete model suite for {symbol}")
    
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
    
    # Create feature scaler
    scaler = create_feature_scaler(X, symbol)
    if scaler is None:
        return False
    
    # Scale features
    X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    
    # Train models for each horizon
    horizons = [5, 10, 20]
    success_count = 0
    
    for horizon in horizons:
        y = labels[f'direction_h{horizon}']
        
        # Skip if not enough data
        if len(y) < 50:
            logger.warning(f"Not enough data for {symbol} h{horizon}: {len(y)} rows")
            continue
        
        # Train LightGBM model
        model, X_train, y_train, X_val, y_val = train_lightgbm_model(X_scaled, y, symbol, horizon)
        if model is None:
            continue
        
        # Create calibrator
        calibrator = create_calibrator(model, X_val, y_val, symbol, horizon)
        if calibrator is None:
            continue
        
        # Create conformal predictor
        conformal = create_conformal_predictor(model, X_val, y_val, symbol, horizon)
        if conformal is None:
            continue
        
        # Save all components
        if save_models(model, calibrator, conformal, scaler, symbol, horizon):
            success_count += 1
    
    logger.info(f"Trained {success_count}/{len(horizons)} complete model suites for {symbol}")
    return success_count > 0

def main():
    """Main function."""
    logger.info("Starting complete model training")
    
    symbols = ['NVDA', 'AMZN', 'META']
    success_count = 0
    
    for symbol in symbols:
        logger.info(f"Processing {symbol}...")
        if train_symbol(symbol):
            success_count += 1
            logger.info(f"✅ Successfully trained complete model suite for {symbol}")
        else:
            logger.error(f"❌ Failed to train complete model suite for {symbol}")
    
    logger.info(f"Training completed: {success_count}/{len(symbols)} symbols successful")
    
    if success_count > 0:
        logger.info("Next steps:")
        logger.info("1. Run sanity check")
        logger.info("2. Test dashboard: streamlit run app.py")

if __name__ == '__main__':
    main()
