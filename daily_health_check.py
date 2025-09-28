#!/usr/bin/env python3
"""
Daily health check for StockPredictor system.
Validates all critical components and fails on warnings.
"""

import sys
import os
import json
import pathlib
import pandas as pd
from datetime import datetime, timedelta
import logging

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from prediction_service import RealTimePredictionService
from features import FEATURES, FEATURE_SET_ID

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_artifacts():
    """Check all required model artifacts are present."""
    logger.info("Checking model artifacts...")
    p = pathlib.Path('models/checkpoints')
    syms = ['AAPL','MSFT','UBER','GOOGL','TSLA','NVDA','AMZN','META']
    
    missing = []
    for s in syms:
        req = [f'lgbm_{s}_h{h}.txt' for h in (5,10,20)] + \
              [f'{s}_h{h}_calibrator.pkl' for h in (5,10,20)] + \
              [f'{s}_h{h}_conformal.json' for h in (5,10,20)] + \
              [f'feature_scaler_{s}.pkl', f'feature_manifest_{s}.json']
        miss = [r for r in req if not (p/r).exists()]
        if miss:
            missing.extend([f"{s}:{m}" for m in miss])
    
    if missing:
        logger.error(f"Missing artifacts: {missing}")
        return False
    
    logger.info("✓ All artifacts present")
    return True

def check_feature_alignment():
    """Check feature alignment between training and serving."""
    logger.info("Checking feature alignment...")
    
    try:
        for s in ['AAPL','MSFT']:  # Sample check
            mf_path = f'models/checkpoints/feature_manifest_{s}.json'
            if os.path.exists(mf_path):
                with open(mf_path, 'r') as f:
                    manifest = json.load(f)
                expected = manifest.get("features", FEATURES)
                
                if expected != FEATURES:
                    logger.error(f"Feature mismatch for {s}: expected {len(expected)}, got {len(FEATURES)}")
                    return False
        
        logger.info("✓ Feature alignment OK")
        return True
    except Exception as e:
        logger.error(f"Feature alignment check failed: {e}")
        return False

def check_data_freshness():
    """Check data is not stale."""
    logger.info("Checking data freshness...")
    
    stale_threshold = 2  # days
    stale_symbols = []
    
    for s in ['AAPL','MSFT','UBER','GOOGL','TSLA','NVDA','AMZN','META']:
        data_path = f'data/raw/{s}_1day.parquet'
        if os.path.exists(data_path):
            df = pd.read_parquet(data_path)
            last_date = df.index[-1].date()
            days_old = (datetime.now().date() - last_date).days
            
            if days_old > stale_threshold:
                stale_symbols.append(f"{s}({days_old}d)")
    
    if stale_symbols:
        logger.error(f"Stale data: {stale_symbols}")
        return False
    
    logger.info("✓ Data freshness OK")
    return True

def check_prediction_service():
    """Check prediction service is working."""
    logger.info("Checking prediction service...")
    
    try:
        svc = RealTimePredictionService()
        test_symbols = ['AAPL','MSFT']
        
        for symbol in test_symbols:
            result = svc.get_live_predictions(symbol, fresh_data=False)
            if not result or 'predictions' not in result:
                logger.error(f"Prediction failed for {symbol}")
                return False
            
            # Check predictions are not static
            for horizon, pred in result['predictions'].items():
                if pred['probability_up'] == 0.5 and pred['confidence'] == 0.0:
                    logger.error(f"Static predictions detected for {symbol} {horizon}")
                    return False
        
        logger.info("✓ Prediction service OK")
        return True
    except Exception as e:
        logger.error(f"Prediction service check failed: {e}")
        return False

def check_conformal_coverage():
    """Check conformal prediction coverage."""
    logger.info("Checking conformal coverage...")
    
    try:
        svc = RealTimePredictionService()
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            for horizon, pred in result['predictions'].items():
                band_width = pred.get('band_width_norm', 0)
                if band_width == 0:
                    logger.error(f"No conformal bands for AAPL {horizon}")
                    return False
        
        logger.info("✓ Conformal coverage OK")
        return True
    except Exception as e:
        logger.error(f"Conformal coverage check failed: {e}")
        return False

def main():
    """Run all health checks."""
    logger.info("Starting daily health check...")
    
    checks = [
        check_artifacts,
        check_feature_alignment,
        check_data_freshness,
        check_prediction_service,
        check_conformal_coverage
    ]
    
    failed = []
    for check in checks:
        try:
            if not check():
                failed.append(check.__name__)
        except Exception as e:
            logger.error(f"Check {check.__name__} failed with exception: {e}")
            failed.append(check.__name__)
    
    if failed:
        logger.error(f"Health check FAILED: {failed}")
        sys.exit(1)
    else:
        logger.info("✓ All health checks passed")
        sys.exit(0)

if __name__ == "__main__":
    main()