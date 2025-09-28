#!/usr/bin/env python3
"""
Fix feature mismatch between training and serving.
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

def get_standard_features():
    """Get the standard feature set that should be used consistently."""
    return [
        'returns_1d', 'returns_3d', 'returns_5d', 'returns_10d', 'returns_20d',
        'rsi_14', 'macd', 'macd_signal', 'macd_histogram',
        'bb_middle', 'bb_upper', 'bb_lower', 'bb_width', 'bb_position',
        'ma_5', 'ma_10', 'ma_20', 'ma_50',
        'volume_ma', 'volume_ratio', 'volume_price_trend',
        'high_low_ratio', 'close_open_ratio', 'price_position',
        'volatility_5d', 'volatility_20d',
        'trend_5d', 'trend_20d'
    ]

def retrain_models_with_consistent_features():
    """Retrain all models with consistent feature set."""
    logger.info("🔄 Retraining models with consistent features...")
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    
    for symbol in symbols:
        logger.info(f"Retraining {symbol}...")
        
        try:
            # Load data
            df = pd.read_parquet(f'data/raw/{symbol}_1day.parquet')
            
            # Build features with consistent set
            df = build_consistent_features(df)
            
            # Create labels
            labels = create_labels(df)
            
            # Align features and labels
            common_idx = df.index.intersection(labels.index)
            df = df.loc[common_idx]
            labels = labels.loc[common_idx]
            
            if len(df) < 100:
                logger.warning(f"Insufficient data for {symbol}: {len(df)} rows")
                continue
            
            # Select only standard features
            feature_cols = [col for col in df.columns if col in get_standard_features()]
            X = df[feature_cols]
            
            # Ensure all standard features are present
            missing_features = set(get_standard_features()) - set(X.columns)
            if missing_features:
                logger.warning(f"Missing features for {symbol}: {missing_features}")
                # Add missing features with zeros
                for feature in missing_features:
                    X[feature] = 0.0
            
            # Reorder columns to match standard order
            X = X[get_standard_features()]
            
            # Train models for each horizon
            horizons = [5, 10, 20]
            for horizon in horizons:
                y = labels[f'direction_h{horizon}']
                
                if len(y) < 50:
                    continue
                
                # Train LightGBM model
                model = train_lightgbm_model(X, y, symbol, horizon)
                if model:
                    save_model_components(model, X, y, symbol, horizon)
            
            logger.info(f"✅ Retrained {symbol}")
            
        except Exception as e:
            logger.error(f"❌ Error retraining {symbol}: {e}")

def build_consistent_features(df):
    """Build features with consistent naming."""
    df = df.copy()
    
    # Returns
    df['returns_1d'] = df['close'].pct_change()
    df['returns_3d'] = df['close'].pct_change(3)
    df['returns_5d'] = df['close'].pct_change(5)
    df['returns_10d'] = df['close'].pct_change(10)
    df['returns_20d'] = df['close'].pct_change(20)
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi_14'] = 100 - (100 / (1 + rs))
    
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
    
    return df

def create_labels(df, horizons=[5, 10, 20]):
    """Create labels for different horizons."""
    labels = pd.DataFrame(index=df.index)
    
    for horizon in horizons:
        # Future return
        future_close = df['close'].shift(-horizon)
        labels[f'return_h{horizon}'] = (future_close / df['close']) - 1
        
        # Direction (1 for up, 0 for down)
        labels[f'direction_h{horizon}'] = (labels[f'return_h{horizon}'] > 0).astype(int)
    
    # Drop rows with NaN labels
    labels = labels.dropna()
    
    return labels

def train_lightgbm_model(X, y, symbol, horizon):
    """Train a LightGBM model."""
    try:
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import accuracy_score
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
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
        
        return model
        
    except Exception as e:
        logger.error(f"Error training LightGBM model: {e}")
        return None

def save_model_components(model, X, y, symbol, horizon):
    """Save all model components."""
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.isotonic import IsotonicRegression
        import pickle
        
        model_dir = Path('models/checkpoints')
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save LightGBM model
        model_path = model_dir / f'lgbm_{symbol}_h{horizon}.txt'
        model.save_model(str(model_path))
        
        # Create and save scaler (only once per symbol)
        if horizon == 5:
            scaler = StandardScaler()
            scaler.fit(X)
            scaler_path = model_dir / f'feature_scaler_{symbol}.pkl'
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
        
        # Create and save calibrator
        y_pred_proba = model.predict(X)
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(y_pred_proba, y)
        calibrator_path = model_dir / f'{symbol}_h{horizon}_calibrator.pkl'
        with open(calibrator_path, 'wb') as f:
            pickle.dump(calibrator, f)
        
        # Create and save conformal predictor
        residuals = np.abs(y_pred_proba - y)
        alpha = 0.1
        quantile = np.quantile(residuals, 1 - alpha)
        conformal_data = {
            'quantile': quantile,
            'alpha': alpha,
            'residuals': residuals
        }
        conformal_path = model_dir / f'{symbol}_h{horizon}_conformal.pkl'
        with open(conformal_path, 'wb') as f:
            pickle.dump(conformal_data, f)
        
        logger.info(f"Saved components for {symbol} h{horizon}")
        
    except Exception as e:
        logger.error(f"Error saving components: {e}")

def main():
    """Main function."""
    logger.info("🔧 Fixing feature mismatch issues")
    
    retrain_models_with_consistent_features()
    
    logger.info("✅ Feature mismatch fix completed")

if __name__ == '__main__':
    main()
