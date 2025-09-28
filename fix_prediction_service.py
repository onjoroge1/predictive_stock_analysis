#!/usr/bin/env python3
"""
Fix prediction service to use consistent features.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def build_consistent_features(df):
    """Build features with consistent naming - same as training."""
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

def get_standard_features():
    """Get the standard feature set."""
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

def test_prediction_with_consistent_features():
    """Test prediction with consistent features."""
    print("🧪 Testing prediction with consistent features...")
    
    try:
        from prediction_service import get_prediction_service
        
        # Initialize service
        service = get_prediction_service()
        
        # Test with AAPL
        symbol = 'AAPL'
        print(f"Testing {symbol}...")
        
        # Get predictions
        predictions = service.get_live_predictions(symbol, fresh_data=False)
        
        if predictions:
            print(f"✅ {symbol}: Got predictions")
            print(f"   Horizons: {list(predictions.keys())}")
            
            # Check prediction structure
            for horizon, pred in predictions.items():
                if isinstance(pred, dict):
                    print(f"   {horizon}: {pred}")
                else:
                    print(f"   {horizon}: {type(pred)}")
        else:
            print(f"❌ {symbol}: No predictions returned")
        
        return predictions is not None
        
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False

def main():
    """Main function."""
    print("🔧 Testing prediction with consistent features")
    
    # Test the feature building function
    print("\n1. Testing feature building...")
    df = pd.read_parquet('data/raw/AAPL_1day.parquet')
    features_df = build_consistent_features(df)
    print(f"✅ Built {len(features_df.columns)} features")
    
    # Check feature names
    standard_features = get_standard_features()
    missing_features = set(standard_features) - set(features_df.columns)
    extra_features = set(features_df.columns) - set(standard_features)
    
    if missing_features:
        print(f"⚠️ Missing features: {missing_features}")
    if extra_features:
        print(f"⚠️ Extra features: {extra_features}")
    
    if not missing_features and not extra_features:
        print("✅ Feature names match exactly")
    
    # Test prediction service
    print("\n2. Testing prediction service...")
    success = test_prediction_with_consistent_features()
    
    if success:
        print("\n🎉 Prediction service working with consistent features!")
    else:
        print("\n❌ Prediction service still has issues")

if __name__ == '__main__':
    main()
