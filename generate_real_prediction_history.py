#!/usr/bin/env python3
"""
Generate real historical predictions for backtesting.

This script creates actual historical predictions by running the models
on historical data, not synthetic placeholders.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, 'src')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_real_historical_predictions():
    """Generate real historical predictions by backtesting the models."""
    print("🔍 Generating Real Historical Predictions")
    print("=" * 50)
    
    try:
        from prediction_service import RealTimePredictionService
        from data_ingest import load_cached_data
        
        # Initialize prediction service
        service = RealTimePredictionService()
        
        # Get working symbols
        working_symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA']
        
        # Create artifacts directory
        artifacts_dir = Path('artifacts')
        artifacts_dir.mkdir(exist_ok=True)
        
        for symbol in working_symbols:
            print(f"\n📊 Processing {symbol}...")
            
            try:
                # Load historical data
                df = load_cached_data(symbol, '1day')
                if df is None or df.empty:
                    print(f"  ❌ No data available for {symbol}")
                    continue
                
                print(f"  📈 Loaded {len(df)} data points from {df.index.min()} to {df.index.max()}")
                
                # Generate predictions for last 100 trading days
                # (going backwards to create historical predictions)
                predictions = []
                lookback_days = min(100, len(df) - 50)  # Leave 50 days for model training
                
                for i in range(lookback_days):
                    # Get data up to this point (simulating historical prediction)
                    historical_date = df.index[-(lookback_days - i)]
                    historical_data = df.iloc[:-(lookback_days - i)]
                    
                    if len(historical_data) < 50:  # Need minimum data for features
                        continue
                    
                    try:
                        # Build features for this historical point
                        from features import FeatureEngine
                        feature_engine = FeatureEngine(service.config['features'])
                        features_df = feature_engine.build_features(historical_data)
                        
                        if features_df.empty or len(features_df) < 10:
                            continue
                        
                        # Get the last available features
                        last_features = features_df.tail(1)
                        
                        # Scale features using the trained scaler
                        if symbol in service.feature_engines:
                            scaled_features = service.feature_engines[symbol].transform_features(last_features)
                        else:
                            # Use a temporary scaler if not available
                            from sklearn.preprocessing import StandardScaler
                            scaler = StandardScaler()
                            scaled_features = scaler.fit_transform(last_features)
                        
                        # Get model predictions for this historical point
                        if symbol in service.models:
                            model_data = service.models[symbol]
                            
                            # Generate predictions for each horizon
                            horizon_predictions = {}
                            for horizon in ['h5', 'h10', 'h20']:
                                if horizon in model_data['lgbm']:
                                    lgbm_model = model_data['lgbm'][horizon]
                                    
                                    # Get prediction
                                    pred_proba = lgbm_model.predict_proba(scaled_features)[0]
                                    direction = 'up' if pred_proba[1] > 0.5 else 'down'
                                    probability = max(pred_proba)
                                    
                                    horizon_predictions[horizon] = {
                                        'direction': direction,
                                        'probability': float(probability),
                                        'confidence': 'high' if probability > 0.7 else 'medium' if probability > 0.6 else 'low'
                                    }
                            
                            # Create prediction entry
                            prediction_entry = {
                                'timestamp': historical_date.isoformat(),
                                'symbol': symbol,
                                'price': float(historical_data['close'].iloc[-1]),
                                'predictions': horizon_predictions,
                                'data_points': len(historical_data),
                                'features_count': len(features_df.columns)
                            }
                            
                            predictions.append(prediction_entry)
                            
                            if len(predictions) % 20 == 0:
                                print(f"    📅 Generated {len(predictions)} predictions up to {historical_date.strftime('%Y-%m-%d')}")
                    
                    except Exception as e:
                        logger.warning(f"Error generating prediction for {symbol} on {historical_date}: {e}")
                        continue
                
                # Save real historical predictions
                if predictions:
                    history_file = artifacts_dir / f"{symbol}_real_predictions.jsonl"
                    
                    with open(history_file, 'w') as f:
                        for pred in predictions:
                            f.write(json.dumps(pred) + '\n')
                    
                    print(f"  ✅ Generated {len(predictions)} real historical predictions")
                    print(f"  💾 Saved to {history_file}")
                    
                    # Show sample prediction
                    if predictions:
                        sample = predictions[-1]
                        print(f"  📋 Sample prediction ({sample['timestamp']}):")
                        for horizon, pred in sample['predictions'].items():
                            print(f"    {horizon}: {pred['direction']} ({pred['probability']:.3f})")
                else:
                    print(f"  ❌ No predictions generated for {symbol}")
            
            except Exception as e:
                print(f"  ❌ Error processing {symbol}: {e}")
                logger.error(f"Error processing {symbol}: {e}")
        
        print(f"\n✅ Real historical prediction generation completed!")
        print(f"📁 Predictions saved in {artifacts_dir}")
        
    except Exception as e:
        print(f"❌ Error in prediction generation: {e}")
        logger.error(f"Error in prediction generation: {e}")

def create_backtest_metrics():
    """Create backtesting metrics from real predictions."""
    print("\n📊 Creating Backtesting Metrics")
    print("=" * 30)
    
    try:
        artifacts_dir = Path('artifacts')
        working_symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA']
        
        for symbol in working_symbols:
            history_file = artifacts_dir / f"{symbol}_real_predictions.jsonl"
            
            if not history_file.exists():
                print(f"  ⚠️ No prediction history found for {symbol}")
                continue
            
            # Load predictions
            predictions = []
            with open(history_file, 'r') as f:
                for line in f:
                    predictions.append(json.loads(line.strip()))
            
            if not predictions:
                print(f"  ⚠️ Empty prediction history for {symbol}")
                continue
            
            # Calculate basic metrics
            total_predictions = len(predictions)
            horizons = ['h5', 'h10', 'h20']
            
            metrics = {
                'symbol': symbol,
                'total_predictions': total_predictions,
                'date_range': {
                    'start': predictions[0]['timestamp'],
                    'end': predictions[-1]['timestamp']
                },
                'horizons': {}
            }
            
            for horizon in horizons:
                horizon_predictions = [p for p in predictions if horizon in p['predictions']]
                
                if horizon_predictions:
                    up_predictions = [p for p in horizon_predictions if p['predictions'][horizon]['direction'] == 'up']
                    down_predictions = [p for p in horizon_predictions if p['predictions'][horizon]['direction'] == 'down']
                    
                    avg_confidence = np.mean([p['predictions'][horizon]['probability'] for p in horizon_predictions])
                    
                    metrics['horizons'][horizon] = {
                        'total': len(horizon_predictions),
                        'up_predictions': len(up_predictions),
                        'down_predictions': len(down_predictions),
                        'up_percentage': len(up_predictions) / len(horizon_predictions) * 100,
                        'avg_confidence': float(avg_confidence),
                        'high_confidence': len([p for p in horizon_predictions if p['predictions'][horizon]['probability'] > 0.7])
                    }
            
            # Save metrics
            metrics_file = artifacts_dir / f"{symbol}_backtest_metrics.json"
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2)
            
            print(f"  ✅ Created backtest metrics for {symbol}")
            print(f"    📈 {total_predictions} predictions")
            print(f"    📅 {metrics['date_range']['start']} to {metrics['date_range']['end']}")
            
            for horizon, data in metrics['horizons'].items():
                print(f"    {horizon}: {data['up_predictions']} up, {data['down_predictions']} down, {data['avg_confidence']:.3f} avg conf")
    
    except Exception as e:
        print(f"❌ Error creating backtest metrics: {e}")
        logger.error(f"Error creating backtest metrics: {e}")

def main():
    """Main function to generate real historical predictions."""
    print("🎯 Generating Real Historical Predictions for Backtesting")
    print("=" * 60)
    
    # Step 1: Generate real historical predictions
    generate_real_historical_predictions()
    
    # Step 2: Create backtesting metrics
    create_backtest_metrics()
    
    print("\n" + "=" * 60)
    print("✅ Real historical prediction generation completed!")
    print("\nNext steps:")
    print("1. Restart the Streamlit dashboard")
    print("2. Check if backtesting metrics are now available")
    print("3. Verify prediction history is real, not synthetic")

if __name__ == '__main__':
    main()
