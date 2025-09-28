#!/usr/bin/env python3
"""
Validate release before deployment.
Comprehensive validation of all system components.
"""

import sys
import os
import json
import pathlib
import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from prediction_service import RealTimePredictionService
from features import FEATURES, FEATURE_SET_ID

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_artifacts():
    """Validate all model artifacts are present and valid."""
    logger.info("Validating artifacts...")
    
    p = pathlib.Path('models/checkpoints')
    syms = ['AAPL','MSFT','UBER','GOOGL','TSLA','NVDA','AMZN','META']
    
    # Check required files
    required_files = []
    for s in syms:
        required_files.extend([
            f'lgbm_{s}_h{h}.txt' for h in (5,10,20)
        ] + [
            f'{s}_h{h}_calibrator.pkl' for h in (5,10,20)
        ] + [
            f'{s}_h{h}_conformal.json' for h in (5,10,20)
        ] + [
            f'feature_scaler_{s}.pkl',
            f'feature_manifest_{s}.json'
        ])
    
    missing = [f for f in required_files if not (p/f).exists()]
    if missing:
        logger.error(f"Missing artifacts: {missing}")
        return False
    
    # Validate file sizes (not empty)
    for f in required_files:
        file_path = p / f
        if file_path.stat().st_size == 0:
            logger.error(f"Empty file: {f}")
            return False
    
    logger.info("✓ Artifacts validation passed")
    return True

def validate_feature_consistency():
    """Validate feature consistency across all symbols."""
    logger.info("Validating feature consistency...")
    
    try:
        # Check feature manifests
        for s in ['AAPL','MSFT','UBER','GOOGL','TSLA','NVDA','AMZN','META']:
            mf_path = f'models/checkpoints/feature_manifest_{s}.json'
            if os.path.exists(mf_path):
                with open(mf_path, 'r') as f:
                    manifest = json.load(f)
                
                # Check feature set ID
                if manifest.get('feature_set_id') != FEATURE_SET_ID:
                    logger.error(f"Feature set ID mismatch for {s}")
                    return False
                
                # Check features match
                manifest_features = manifest.get('features', [])
                if manifest_features != FEATURES:
                    logger.error(f"Feature list mismatch for {s}")
                    return False
        
        logger.info("✓ Feature consistency validation passed")
        return True
    except Exception as e:
        logger.error(f"Feature consistency validation failed: {e}")
        return False

def validate_model_loading():
    """Validate all models can be loaded successfully."""
    logger.info("Validating model loading...")
    
    try:
        svc = RealTimePredictionService()
        
        # Check all symbols can be loaded
        for s in ['AAPL','MSFT','UBER','GOOGL','TSLA','NVDA','AMZN','META']:
            if s not in svc.models:
                logger.error(f"Model not loaded for {s}")
                return False
            
            models = svc.models[s]
            if not models.get('horizons'):
                logger.error(f"No horizons loaded for {s}")
                return False
        
        logger.info("✓ Model loading validation passed")
        return True
        except Exception as e:
        logger.error(f"Model loading validation failed: {e}")
        return False

def validate_predictions():
    """Validate predictions are working and not static."""
    logger.info("Validating predictions...")
    
    try:
        svc = RealTimePredictionService()
        test_symbols = ['AAPL','MSFT','UBER','GOOGL']
        
        for symbol in test_symbols:
            result = svc.get_live_predictions(symbol, fresh_data=False)
            
            if not result:
                logger.error(f"No prediction result for {symbol}")
                return False
            
            if 'predictions' not in result:
                logger.error(f"No predictions in result for {symbol}")
                            return False
                
            # Check predictions are not static
            static_count = 0
            for horizon, pred in result['predictions'].items():
                # Skip non-prediction entries like 'regime' and 'band_width_norm_h10'
                if isinstance(pred, dict) and 'probability_up' in pred:
                    if pred['probability_up'] == 0.5 and pred['confidence'] == 0.0:
                        static_count += 1
            
            if static_count == len(result['predictions']):
                logger.error(f"All predictions are static for {symbol}")
            return False
            
        logger.info("✓ Predictions validation passed")
        return True
    except Exception as e:
        logger.error(f"Predictions validation failed: {e}")
        return False

def validate_conformal_predictors():
    """Validate conformal predictors are working."""
    logger.info("Validating conformal predictors...")
    
    try:
        svc = RealTimePredictionService()
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            for horizon, pred in result['predictions'].items():
                # Skip non-prediction entries like 'regime' and 'band_width_norm_h10'
                if isinstance(pred, dict) and 'band_width_norm' in pred:
                    # Check band width is reasonable
                    band_width = pred.get('band_width_norm', 0)
                    if band_width <= 0 or band_width > 1.0:
                        logger.error(f"Invalid band width for AAPL {horizon}: {band_width}")
                        return False
                    
                    # Check bands are ordered correctly
                    p10, p50, p90 = pred.get('band_p10', 0), pred.get('band_p50', 0), pred.get('band_p90', 0)
                    if not (p10 <= p50 <= p90):
                        logger.error(f"Band ordering incorrect for AAPL {horizon}")
                        return False
        
        logger.info("✓ Conformal predictors validation passed")
        return True
    except Exception as e:
        logger.error(f"Conformal predictors validation failed: {e}")
        return False

def validate_data_quality():
    """Validate data quality and freshness."""
    logger.info("Validating data quality...")
    
    try:
        stale_threshold = 3  # days
        min_rows = 100
        
        for s in ['AAPL','MSFT','UBER','GOOGL','TSLA','NVDA','AMZN','META']:
            data_path = f'data/raw/{s}_1day.parquet'
            if not os.path.exists(data_path):
                logger.error(f"Data file missing: {s}")
                return False
            
            df = pd.read_parquet(data_path)
            
            # Check data size
            if len(df) < min_rows:
                logger.error(f"Insufficient data for {s}: {len(df)} rows")
                return False
            
            # Check data freshness
            last_date = df.index[-1].date()
            days_old = (datetime.now().date() - last_date).days
            if days_old > stale_threshold:
                logger.error(f"Stale data for {s}: {days_old} days old")
                return False
            
            # Check required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required_cols):
                logger.error(f"Missing columns for {s}")
                return False
        
        logger.info("✓ Data quality validation passed")
            return True
    except Exception as e:
        logger.error(f"Data quality validation failed: {e}")
        return False

def main():
    """Run all validation checks."""
    logger.info("Starting release validation...")
    
    validations = [
        validate_artifacts,
        validate_feature_consistency,
        validate_model_loading,
        validate_predictions,
        validate_conformal_predictors,
        validate_data_quality
    ]
    
    failed = []
    for validation in validations:
        try:
            if not validation():
                failed.append(validation.__name__)
        except Exception as e:
            logger.error(f"Validation {validation.__name__} failed with exception: {e}")
            failed.append(validation.__name__)
    
    if failed:
        logger.error(f"Release validation FAILED: {failed}")
        sys.exit(1)
    else:
        logger.info("✓ All validations passed - Release ready!")
        sys.exit(0)

if __name__ == "__main__":
    main()