#!/usr/bin/env python3
"""
Comprehensive sanity tests for the prediction system.
Tests artifacts, bundles, confidence, and feature alignment.
"""

import os
import sys
import json
import pathlib
import hashlib
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any

# Add src to path
sys.path.insert(0, 'src')

def test_artifacts_present() -> Tuple[bool, List[str]]:
    """Test that all required model artifacts are present."""
    
    print("🧪 Testing artifacts present...")
    
    checkpoints_dir = pathlib.Path("models/checkpoints")
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    issues = []
    
    for symbol in symbols:
        required_files = [
            # Models
            f"lgbm_{symbol}_h5.txt",
            f"lgbm_{symbol}_h10.txt", 
            f"lgbm_{symbol}_h20.txt",
            # Calibrators
            f"{symbol}_h5_calibrator.pkl",
            f"{symbol}_h10_calibrator.pkl",
            f"{symbol}_h20_calibrator.pkl",
            # Conformal predictors
            f"{symbol}_h5_conformal.pkl",
            f"{symbol}_h10_conformal.pkl",
            f"{symbol}_h20_conformal.pkl",
            # Scalers and manifests
            f"feature_scaler_{symbol}.pkl",
            f"feature_manifest_{symbol}.json"
        ]
        
        missing = [f for f in required_files if not (checkpoints_dir / f).exists()]
        if missing:
            issues.append(f"[{symbol}] missing: {', '.join(missing)}")
    
    if issues:
        print("❌ Artifacts test FAILED:")
        for issue in issues:
            print(f"  {issue}")
        return False, issues
    else:
        print("✅ All artifacts present")
        return True, []

def test_feature_alignment() -> Tuple[bool, List[str]]:
    """Test feature alignment across all manifests."""
    
    print("🧪 Testing feature alignment...")
    
    try:
        from features import FEATURES
        
        checkpoints_dir = pathlib.Path("models/checkpoints")
        issues = []
        
        for manifest_file in checkpoints_dir.glob("feature_manifest_*.json"):
            symbol = manifest_file.stem.split("_")[-1]
            
            try:
                with open(manifest_file, 'r') as f:
                    manifest = json.load(f)
                
                manifest_features = manifest.get("features", [])
                
                if manifest_features != FEATURES:
                    issues.append(f"Feature mismatch for {symbol}: expected {len(FEATURES)} features, got {len(manifest_features)}")
                    
            except Exception as e:
                issues.append(f"Error reading manifest for {symbol}: {e}")
        
        if issues:
            print("❌ Feature alignment test FAILED:")
            for issue in issues:
                print(f"  {issue}")
            return False, issues
        else:
            print("✅ Feature alignment OK for all manifests")
            return True, []
            
    except ImportError:
        print("⚠️  Cannot import FEATURES - skipping feature alignment test")
        return True, []

def test_bundle_smoke() -> Tuple[bool, List[str]]:
    """Test that prediction bundles can be generated without crashes."""
    
    print("🧪 Testing bundle smoke...")
    
    try:
        from prediction_service import RealTimePredictionService
        
        service = RealTimePredictionService()
        issues = []
        
        # Test symbols that should have models
        test_symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA']
        
        for symbol in test_symbols:
            try:
                bundle = service.get_live_predictions(symbol, fresh_data=False)
                
                if not bundle:
                    issues.append(f"{symbol}: No bundle returned")
                    continue
                
                if 'predictions' not in bundle:
                    issues.append(f"{symbol}: Missing 'predictions' in bundle")
                
                if 'trading_decision' not in bundle:
                    issues.append(f"{symbol}: Missing 'trading_decision' in bundle")
                
                # Check predictions structure
                predictions = bundle.get('predictions', {})
                if not predictions:
                    issues.append(f"{symbol}: Empty predictions")
                
                # Check each horizon
                for horizon in ['h5', 'h10', 'h20']:
                    if horizon in predictions:
                        pred = predictions[horizon]
                        if not isinstance(pred, dict):
                            issues.append(f"{symbol} {horizon}: Prediction not a dict")
                        else:
                            required_keys = ['probability_up', 'direction_pred', 'expected_return']
                            for key in required_keys:
                                if key not in pred:
                                    issues.append(f"{symbol} {horizon}: Missing '{key}'")
                
            except Exception as e:
                issues.append(f"{symbol}: Bundle generation failed - {e}")
        
        if issues:
            print("❌ Bundle smoke test FAILED:")
            for issue in issues:
                print(f"  {issue}")
            return False, issues
        else:
            print("✅ Bundle smoke test passed")
            return True, []
            
    except Exception as e:
        print(f"❌ Bundle smoke test FAILED - Service error: {e}")
        return False, [f"Service error: {e}"]

def test_confidence_behavior() -> Tuple[bool, List[str]]:
    """Test that confidence behaves as expected."""
    
    print("🧪 Testing confidence behavior...")
    
    try:
        from prediction_service import RealTimePredictionService
        
        service = RealTimePredictionService()
        issues = []
        
        # Test with a symbol that should work
        bundle = service.get_live_predictions('AAPL', fresh_data=False)
        
        if not bundle or 'predictions' not in bundle:
            issues.append("Cannot test confidence - no bundle generated")
            return False, issues
        
        predictions = bundle['predictions']
        confidence_meta = bundle.get('confidence_meta', {})
        
        # Check confidence structure
        if 'chosen_horizon' not in bundle:
            issues.append("Missing 'chosen_horizon' in bundle")
        
        if 'confidence_meta' not in bundle:
            issues.append("Missing 'confidence_meta' in bundle")
        else:
            meta = confidence_meta
            required_meta = ['precision', 'uncertainty_mult', 'perf_mult']
            for key in required_meta:
                if key not in meta:
                    issues.append(f"Missing '{key}' in confidence_meta")
        
        # Test confidence values are reasonable
        for horizon, pred in predictions.items():
            if isinstance(pred, dict) and 'confidence' in pred:
                conf = pred['confidence']
                if not isinstance(conf, (int, float)):
                    issues.append(f"{horizon}: Confidence not numeric")
                elif conf < 0 or conf > 1:
                    issues.append(f"{horizon}: Confidence out of range [0,1]: {conf}")
        
        if issues:
            print("❌ Confidence behavior test FAILED:")
            for issue in issues:
                print(f"  {issue}")
            return False, issues
        else:
            print("✅ Confidence behavior test passed")
            return True, []
            
    except Exception as e:
        print(f"❌ Confidence behavior test FAILED: {e}")
        return False, [f"Confidence test error: {e}"]

def test_conformal_wrapper() -> Tuple[bool, List[str]]:
    """Test ConformalWrapper functionality."""
    
    print("🧪 Testing ConformalWrapper...")
    
    try:
        from conformal_wrap import ConformalWrapper
        
        issues = []
        
        # Test with dict-based predictor
        test_dict = {
            'quantile': 0.385,
            'alpha': 0.1,
            'residuals': pd.Series([0.01, 0.02, -0.01, 0.03, -0.02])
        }
        
        wrapper_dict = ConformalWrapper(test_dict)
        
        try:
            ret_p10, ret_p50, ret_p90 = wrapper_dict.ret_quantiles()
            if not all(isinstance(x, np.ndarray) for x in [ret_p10, ret_p50, ret_p90]):
                issues.append("ConformalWrapper dict: Return types not numpy arrays")
        except Exception as e:
            issues.append(f"ConformalWrapper dict: Error getting quantiles - {e}")
        
        # Test has_valid_quantiles
        if not wrapper_dict.has_valid_quantiles():
            issues.append("ConformalWrapper dict: has_valid_quantiles returned False")
        
        # Test uncertainty multiplier
        try:
            uncertainty_mult = wrapper_dict.get_uncertainty_multiplier()
            if not isinstance(uncertainty_mult, (int, float)):
                issues.append("ConformalWrapper: Uncertainty multiplier not numeric")
            elif uncertainty_mult < 0 or uncertainty_mult > 2:
                issues.append(f"ConformalWrapper: Uncertainty multiplier out of range: {uncertainty_mult}")
        except Exception as e:
            issues.append(f"ConformalWrapper: Error getting uncertainty multiplier - {e}")
        
        if issues:
            print("❌ ConformalWrapper test FAILED:")
            for issue in issues:
                print(f"  {issue}")
            return False, issues
        else:
            print("✅ ConformalWrapper test passed")
            return True, []
            
    except Exception as e:
        print(f"❌ ConformalWrapper test FAILED: {e}")
        return False, [f"ConformalWrapper error: {e}"]

def run_all_tests() -> Dict[str, Tuple[bool, List[str]]]:
    """Run all sanity tests and return results."""
    
    print("🚀 Running comprehensive sanity tests...")
    print("=" * 60)
    
    tests = {
        'artifacts': test_artifacts_present,
        'feature_alignment': test_feature_alignment,
        'bundle_smoke': test_bundle_smoke,
        'confidence_behavior': test_confidence_behavior,
        'conformal_wrapper': test_conformal_wrapper
    }
    
    results = {}
    
    for test_name, test_func in tests.items():
        print(f"\n📋 Running {test_name} test...")
        try:
            success, issues = test_func()
            results[test_name] = (success, issues)
        except Exception as e:
            print(f"❌ {test_name} test CRASHED: {e}")
            results[test_name] = (False, [f"Test crashed: {e}"])
        print("-" * 40)
    
    return results

def print_summary(results: Dict[str, Tuple[bool, List[str]]]):
    """Print test summary."""
    
    print("\n" + "=" * 60)
    print("📊 SANITY TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for success, _ in results.values() if success)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED - System is healthy!")
        return True
    else:
        print("❌ Some tests failed:")
        for test_name, (success, issues) in results.items():
            if not success:
                print(f"  • {test_name}: {len(issues)} issues")
        return False

if __name__ == "__main__":
    results = run_all_tests()
    all_passed = print_summary(results)
    sys.exit(0 if all_passed else 1)
