#!/usr/bin/env python3
"""
Test script to demonstrate real predictions with trained models.
"""

import os
import sys
import logging
import yaml
import pickle
import json
from datetime import datetime
import pandas as pd
import numpy as np

# Add src to path
sys.path.append('src')

from data_ingest import sync_symbol, load_cached_data
from features import FeatureEngine, build_sequences
from models_lgbm import LGBMDirectionModel

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config():
    """Load configuration from YAML file."""
    with open('config/settings.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_trained_models(symbol='AAPL'):
    """Load trained models for a symbol."""
    
    models = {}
    
    # Load feature scaler
    scaler_path = f"models/checkpoints/feature_scaler_{symbol}.pkl"
    if os.path.exists(scaler_path):
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        logger.info(f"Loaded feature scaler for {symbol}")
    else:
        logger.error(f"Feature scaler not found for {symbol}")
        return None
    
    # Load LightGBM models
    lgbm_model = LGBMDirectionModel({})
    horizons = [5, 10, 20]
    
    loaded_horizons = []
    for h in horizons:
        horizon_name = f'h{h}'
        model_path = f"models/checkpoints/lgbm_{horizon_name}.txt"
        
        if os.path.exists(model_path):
            lgbm_model.load_model(horizon_name, model_path)
            loaded_horizons.append(horizon_name)
            logger.info(f"Loaded LightGBM model for horizon {horizon_name}")
        else:
            logger.warning(f"LightGBM model not found for horizon {horizon_name}")
    
    if not loaded_horizons:
        logger.error("No LightGBM models found")
        return None
    
    models = {
        'scaler': scaler,
        'lgbm': lgbm_model,
        'horizons': loaded_horizons
    }
    
    return models

def make_predictions(symbol='AAPL'):
    """Make predictions for a symbol using trained models."""
    
    logger.info(f"Making predictions for {symbol}")
    
    # Load configuration
    config = load_config()
    
    # Load trained models
    models = load_trained_models(symbol)
    if models is None:
        logger.error("Failed to load models")
        return None
    
    # Fetch fresh data from API before making predictions
    logger.info(f"Fetching fresh data for {symbol}")
    api_key = os.getenv('TWELVE_DATA_API_KEY', 'demo')
    
    df = sync_symbol(
        symbol=symbol,
        interval=config['data']['interval'],
        lookback_days=config['data']['history_days'],
        api_key=api_key,
        tz=config['data'].get('tz', 'America/New_York')
    )
    
    if df is None or df.empty:
        logger.error(f"No data available for {symbol}")
        return None
    
    # Use only the latest data for prediction (last 200 bars)
    df_recent = df.tail(200).copy()
    logger.info(f"Using {len(df_recent)} recent bars for prediction")
    
    # Build features
    feature_engine = FeatureEngine(config['features'])
    features_df = feature_engine.build_features(df_recent)
    
    if features_df.empty:
        logger.error("Failed to build features")
        return None
    
    # Scale features using trained scaler
    feature_engine.scaler = models['scaler']
    feature_engine.fitted = True
    features_scaled = feature_engine.transform_features(features_df)
    
    # Use the most recent complete sample for prediction
    latest_features = features_scaled.tail(1)
    
    logger.info(f"Making predictions with feature shape: {latest_features.shape}")
    
    # Make predictions
    predictions = {}
    
    for horizon in models['horizons']:
        try:
            # Get probability prediction
            prob = models['lgbm'].predict_proba(latest_features, horizon)
            # Get binary prediction
            pred = models['lgbm'].predict(latest_features, horizon)
            
            predictions[horizon] = {
                'probability_up': float(prob[0]) if len(prob) > 0 else 0.0,
                'direction_pred': int(pred[0]) if len(pred) > 0 else 0,
                'confidence': abs(float(prob[0]) - 0.5) * 2 if len(prob) > 0 else 0.0
            }
            
            logger.info(f"Horizon {horizon}: P(up)={prob[0]:.3f}, Direction={'UP' if pred[0] else 'DOWN'}")
            
        except Exception as e:
            logger.error(f"Error making prediction for horizon {horizon}: {e}")
            predictions[horizon] = None
    
    # Add metadata
    result = {
        'symbol': symbol,
        'timestamp': datetime.now().isoformat(),
        'latest_price': float(df_recent['close'].iloc[-1]),
        'latest_time': str(df_recent.index[-1]),
        'predictions': predictions
    }
    
    return result

def main():
    """Main prediction test function."""
    
    logger.info("Starting prediction test...")
    
    # Test with AAPL (the symbol we trained on)
    symbol = 'AAPL'
    
    try:
        predictions = make_predictions(symbol)
        
        if predictions:
            # Save predictions
            output_path = 'artifacts/test_predictions.json'
            with open(output_path, 'w') as f:
                json.dump(predictions, f, indent=2)
            
            logger.info(f"Predictions saved to {output_path}")
            
            # Print summary
            print("\n" + "="*50)
            print(f"PREDICTIONS FOR {symbol}")
            print("="*50)
            print(f"Latest Price: ${predictions['latest_price']:.2f}")
            print(f"Prediction Time: {predictions['latest_time']}")
            print()
            
            for horizon, pred in predictions['predictions'].items():
                if pred:
                    direction = "📈 UP" if pred['direction_pred'] else "📉 DOWN"
                    confidence = pred['confidence'] * 100
                    prob = pred['probability_up'] * 100
                    
                    print(f"Horizon {horizon.upper()}: {direction}")
                    print(f"  Probability Up: {prob:.1f}%")
                    print(f"  Confidence: {confidence:.1f}%")
                    print()
            
            print("✅ Prediction test completed successfully!")
            print("Real predictions are now working with trained models.")
            
        else:
            logger.error("Failed to make predictions")
            print("❌ Prediction test failed")
            
    except Exception as e:
        logger.error(f"Error in prediction test: {e}", exc_info=True)
        print(f"❌ Prediction test failed: {e}")

if __name__ == "__main__":
    main()