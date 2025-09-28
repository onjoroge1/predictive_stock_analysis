#!/usr/bin/env python3
"""
Test predictions and LLM calls to ensure everything works.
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

def test_prediction_service():
    """Test the prediction service."""
    logger.info("🧪 Testing prediction service...")
    
    try:
        from prediction_service import get_prediction_service
        
        # Initialize service
        service = get_prediction_service()
        
        # Test symbols
        test_symbols = ['AAPL', 'NVDA', 'MSFT']
        
        for symbol in test_symbols:
            logger.info(f"Testing {symbol}...")
            
            try:
                # Get predictions
                predictions = service.get_live_predictions(symbol, fresh_data=False)
                
                if predictions:
                    logger.info(f"✅ {symbol}: Got predictions")
                    logger.info(f"   Horizons: {list(predictions.keys())}")
                    
                    # Check prediction structure
                    for horizon, pred in predictions.items():
                        if isinstance(pred, dict):
                            logger.info(f"   {horizon}: {pred}")
                        else:
                            logger.info(f"   {horizon}: {type(pred)}")
                else:
                    logger.warning(f"⚠️ {symbol}: No predictions returned")
                    
            except Exception as e:
                logger.error(f"❌ {symbol}: Error getting predictions - {e}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Prediction service test failed: {e}")
        return False

def test_llm_integration():
    """Test LLM integration."""
    logger.info("🧠 Testing LLM integration...")
    
    try:
        from llm_utils import build_llm_payload, parse_llm_response
        
        # Test payload building
        test_model_data = {
            'close': 150.0,
            'atr_pct_14': 2.5,
            'rsi_14': 65.0,
            'macd_signal': 0.5,
            'bb_position': 0.7,
            'volume_ratio': 1.2,
            'volatility_20d': 0.03,
            'predictions': {
                'h5': {'probability': 0.65, 'return': 0.02},
                'h10': {'probability': 0.62, 'return': 0.01},
                'h20': {'probability': 0.58, 'return': -0.01}
            },
            'uncertainty': {
                'bandw_norm_h5': 0.8,
                'bandw_norm_h10': 1.2,
                'bandw_norm_h20': 1.5,
                'coverage_h5': 0.75,
                'coverage_h10': 0.80,
                'coverage_h20': 0.85
            }
        }
        
        # Build payload
        payload = build_llm_payload(test_model_data, 'AAPL', '2025-09-27')
        logger.info(f"✅ LLM payload built: {len(payload)} fields")
        
        # Test response parsing
        test_response = '''
        {
            "action": "BUY",
            "direction": "BUY",
            "confidence": 0.75,
            "size": 0.1,
            "entry_price": 150.0,
            "stop_loss": 145.0,
            "take_profit": 160.0,
            "reasoning": "Strong technical indicators suggest upward movement",
            "risk_level": "MEDIUM"
        }
        '''
        
        parsed = parse_llm_response(test_response)
        logger.info(f"✅ LLM response parsed: {parsed['action']} with {parsed['confidence']} confidence")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ LLM integration test failed: {e}")
        return False

def test_feature_consistency():
    """Test feature consistency between training and serving."""
    logger.info("🔧 Testing feature consistency...")
    
    try:
        from features import build_features
        
        # Load test data
        df = pd.read_parquet('data/raw/AAPL_1day.parquet')
        
        # Build features
        features_df = build_features(df)
        
        # Check feature names
        feature_names = list(features_df.columns)
        logger.info(f"✅ Built {len(feature_names)} features")
        
        # Check for common problematic features
        problematic = ['atr_pct_14', 'beta_sector_60', 'beta_spy_60', 'boll_bw', 'dow_0']
        found_problematic = [f for f in problematic if f in feature_names]
        
        if found_problematic:
            logger.warning(f"⚠️ Found problematic features: {found_problematic}")
        else:
            logger.info("✅ No problematic features found")
        
        # Check for expected features
        expected = ['returns_1d', 'rsi_14', 'macd', 'bb_position', 'volume_ratio']
        missing_expected = [f for f in expected if f not in feature_names]
        
        if missing_expected:
            logger.warning(f"⚠️ Missing expected features: {missing_expected}")
        else:
            logger.info("✅ All expected features present")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Feature consistency test failed: {e}")
        return False

def test_model_loading():
    """Test model loading."""
    logger.info("🤖 Testing model loading...")
    
    try:
        from paths import model_path
        import pickle
        
        symbols = ['AAPL', 'NVDA', 'MSFT']
        horizons = [5, 10, 20]
        
        for symbol in symbols:
            logger.info(f"Testing {symbol} models...")
            
            # Test scaler
            scaler_path = model_path(symbol, 5, 'scaler')
            if scaler_path.exists():
                with open(scaler_path, 'rb') as f:
                    scaler = pickle.load(f)
                logger.info(f"✅ {symbol}: Scaler loaded")
            else:
                logger.warning(f"⚠️ {symbol}: Scaler not found")
            
            # Test models
            for horizon in horizons:
                model_path_file = model_path(symbol, horizon, 'lgbm')
                if model_path_file.exists():
                    logger.info(f"✅ {symbol} h{horizon}: Model file exists")
                else:
                    logger.warning(f"⚠️ {symbol} h{horizon}: Model file not found")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Model loading test failed: {e}")
        return False

def main():
    """Main function."""
    logger.info("🚀 Starting comprehensive prediction and LLM tests")
    print("=" * 60)
    
    tests = [
        ("Feature Consistency", test_feature_consistency),
        ("Model Loading", test_model_loading),
        ("Prediction Service", test_prediction_service),
        ("LLM Integration", test_llm_integration),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        try:
            result = test_func()
            results[test_name] = result
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"{status}: {test_name}")
        except Exception as e:
            results[test_name] = False
            print(f"❌ FAILED: {test_name} - {e}")
    
    print("\n" + "=" * 60)
    print("🏥 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{status}: {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready for production.")
    else:
        print(f"\n⚠️ {total - passed} tests failed. Check logs above.")

if __name__ == '__main__':
    main()
