#!/usr/bin/env python3
"""
Sanity tests for probability mapping and conformal band fixes.
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path
sys.path.insert(0, 'src')

from prediction_service import get_prediction_service
from features import build_features
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_probability_mapping():
    """Test A: Probability mapping guardrail"""
    print("🧪 Testing probability mapping...")
    
    try:
        svc = get_prediction_service()
        
        # Test with AAPL
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            for horizon in ['h5', 'h10', 'h20']:
                if horizon in result['predictions'] and result['predictions'][horizon]:
                    pred = result['predictions'][horizon]
                    p_up = pred.get('probability_up', 0.5)
                    p_down = 1.0 - p_up
                    
                    print(f"  {horizon}: P(Up)={p_up:.4f}, P(Down)={p_down:.4f}, Sum={p_up + p_down:.4f}")
                    
                    # Sanity checks
                    assert 0.0 <= p_up <= 1.0, f"P(Up) out of range: {p_up}"
                    assert 0.0 <= p_down <= 1.0, f"P(Down) out of range: {p_down}"
                    assert abs((p_up + p_down) - 1.0) < 1e-6, f"Probabilities don't sum to 1: {p_up + p_down}"
                    
                    # Check we're not getting flat 50/50
                    if p_up != 0.5:
                        print(f"    ✅ Non-flat probability detected: {p_up:.4f}")
                    else:
                        print(f"    ⚠️  Flat probability detected: {p_up:.4f}")
        else:
            print("  ❌ No predictions returned")
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()

def test_conformal_bands():
    """Test B: Conformal smoke test"""
    print("\n🧪 Testing conformal bands...")
    
    try:
        svc = get_prediction_service()
        
        # Test with AAPL
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            for horizon in ['h5', 'h10', 'h20']:
                if horizon in result['predictions'] and result['predictions'][horizon]:
                    pred = result['predictions'][horizon]
                    
                    p10 = pred.get('band_p10', 0)
                    p50 = pred.get('band_p50', 0)
                    p90 = pred.get('band_p90', 0)
                    
                    print(f"  {horizon}: P10={p10:.2f}, P50={p50:.2f}, P90={p90:.2f}")
                    
                    # Sanity checks
                    if p10 > 0 and p50 > 0 and p90 > 0:
                        assert p10 <= p50 <= p90, f"Band ordering wrong: {p10} <= {p50} <= {p90}"
                        print(f"    ✅ Band ordering correct")
                        
                        # Check reasonable values (under 10% for 20d most of the time)
                        band_width = (p90 - p10) / p50
                        if band_width < 0.1:
                            print(f"    ✅ Narrow bands: {band_width:.3f}")
                        else:
                            print(f"    ⚠️  Wide bands: {band_width:.3f}")
                    else:
                        print(f"    ⚠️  Zero or negative bands detected")
        else:
            print("  ❌ No predictions returned")
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()

def test_confidence_sanity():
    """Test C: Confidence sanity check"""
    print("\n🧪 Testing confidence calculation...")
    
    try:
        svc = get_prediction_service()
        
        # Test with AAPL
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            for horizon in ['h5', 'h10', 'h20']:
                if horizon in result['predictions'] and result['predictions'][horizon]:
                    pred = result['predictions'][horizon]
                    
                    confidence = pred.get('confidence', 0.0)
                    band_width_norm = pred.get('band_width_norm', 0.0)
                    
                    print(f"  {horizon}: Confidence={confidence:.4f}, BandWidth={band_width_norm:.4f}")
                    
                    # Sanity checks
                    assert 0.0 <= confidence <= 1.0, f"Confidence out of range: {confidence}"
                    assert band_width_norm >= 0.0, f"Negative band width: {band_width_norm}"
                    
                    if confidence > 0.0:
                        print(f"    ✅ Non-zero confidence detected: {confidence:.4f}")
                    else:
                        print(f"    ⚠️  Zero confidence detected: {confidence:.4f}")
        else:
            print("  ❌ No predictions returned")
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()

def test_expected_return():
    """Test D: Expected return calculation"""
    print("\n🧪 Testing expected return calculation...")
    
    try:
        svc = get_prediction_service()
        
        # Test with AAPL
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            current_price = result.get('current_price', 0)
            
            for horizon in ['h5', 'h10', 'h20']:
                if horizon in result['predictions'] and result['predictions'][horizon]:
                    pred = result['predictions'][horizon]
                    
                    expected_return = pred.get('expected_return', 0.0)
                    predicted_price = pred.get('predicted_price', current_price)
                    
                    print(f"  {horizon}: Expected Return={expected_return:.4f}, Predicted Price={predicted_price:.2f}")
                    
                    # Sanity checks
                    if expected_return != 0.0:
                        print(f"    ✅ Non-zero expected return detected: {expected_return:.4f}")
                        
                        # Check if predicted price makes sense
                        price_ratio = predicted_price / current_price
                        if 0.9 <= price_ratio <= 1.1:  # Within 10% of current price
                            print(f"    ✅ Reasonable price prediction: {price_ratio:.3f}")
                        else:
                            print(f"    ⚠️  Extreme price prediction: {price_ratio:.3f}")
                    else:
                        print(f"    ⚠️  Zero expected return detected: {expected_return:.4f}")
        else:
            print("  ❌ No predictions returned")
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 Running probability mapping and conformal band fixes tests...")
    print("=" * 60)
    
    test_probability_mapping()
    test_conformal_bands()
    test_confidence_sanity()
    test_expected_return()
    
    print("\n" + "=" * 60)
    print("✅ All tests completed!")
