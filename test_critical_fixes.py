#!/usr/bin/env python3
"""
Test the critical fixes for double scaling, ATR%, and conformal schema.
"""

from src.prediction_service import get_prediction_service

def test_critical_fixes():
    """Test all the critical fixes."""
    print("=== CRITICAL FIXES VERIFICATION TEST ===")
    
    svc = get_prediction_service()
    res = svc.get_live_predictions('AAPL', fresh_data=False)
    
    print(f"Current Price: ${res['current_price']:.2f}")
    print()
    
    # Test 1: Classifier math - should not be stuck at 0.5
    print("1. CLASSIFIER MATH TEST:")
    for h, p in res['predictions'].items():
        if h.startswith('h'):
            p_up = p.get('probability_up', 0.5)
            p_dn = p.get('probability_down', 0.5)
            print(f"  {h}: P(up)={p_up:.4f}, P(down)={p_dn:.4f}, Sum={p_up + p_dn:.4f}")
            if p_up == 0.5 and p_dn == 0.5:
                print(f"    ❌ STUCK AT 0.5 - classifier issue!")
            else:
                print(f"    ✅ Dynamic probabilities detected")
    print()
    
    # Test 2: Expected return math (log→arith)
    print("2. EXPECTED RETURN MATH TEST:")
    for h, p in res['predictions'].items():
        if h.startswith('h'):
            exp_ret = p.get('expected_return', 0.0)
            pred_price = p.get('predicted_price', res['current_price'])
            current_price = res['current_price']
            
            # Check if predicted_price ≈ current_price * exp(mu_log)
            # where exp_ret = exp(mu_log) - 1, so exp(mu_log) = 1 + exp_ret
            expected_price = current_price * (1 + exp_ret)
            price_diff = abs(pred_price - expected_price)
            
            print(f"  {h}: Expected Return={exp_ret:.4f} ({exp_ret*100:.2f}%)")
            print(f"    Predicted Price=${pred_price:.2f}, Expected=${expected_price:.2f}")
            print(f"    Price Diff=${price_diff:.2f}")
            if price_diff < 0.01:  # Within 1 cent
                print(f"    ✅ Math consistent")
            else:
                print(f"    ❌ Math inconsistent!")
    print()
    
    # Test 3: Bands + ordering
    print("3. BANDS + ORDERING TEST:")
    for h, p in res['predictions'].items():
        if h.startswith('h'):
            ret_p10 = p.get('ret_p10', 0.0)
            ret_p50 = p.get('ret_p50', 0.0)
            ret_p90 = p.get('ret_p90', 0.0)
            band_p10 = p.get('band_p10', res['current_price'])
            band_p50 = p.get('band_p50', res['current_price'])
            band_p90 = p.get('band_p90', res['current_price'])
            
            print(f"  {h}:")
            print(f"    Return Bands: {ret_p10:.4f} ≤ {ret_p50:.4f} ≤ {ret_p90:.4f}")
            print(f"    Price Bands: ${band_p10:.2f} ≤ ${band_p50:.2f} ≤ ${band_p90:.2f}")
            
            ret_ordered = ret_p10 <= ret_p50 <= ret_p90
            price_ordered = band_p10 <= band_p50 <= band_p90
            
            if ret_ordered and price_ordered:
                print(f"    ✅ Bands properly ordered")
            else:
                print(f"    ❌ Band ordering issue!")
    print()
    
    # Test 4: Confidence inputs (should be non-zero and reasonable)
    print("4. CONFIDENCE INPUTS TEST:")
    for h, p in res['predictions'].items():
        if h.startswith('h'):
            confidence = p.get('confidence', 0.0)
            print(f"  {h}: Confidence={confidence:.4f}")
            if confidence > 0.0:
                print(f"    ✅ Non-zero confidence detected")
            else:
                print(f"    ❌ Zero confidence - ATR% issue!")
    print()
    
    # Test 5: Overall consistency check
    print("5. OVERALL CONSISTENCY CHECK:")
    issues = []
    
    for h, p in res['predictions'].items():
        if h.startswith('h'):
            # Check for flat 50/0/0 symptoms
            p_up = p.get('probability_up', 0.5)
            exp_ret = p.get('expected_return', 0.0)
            confidence = p.get('confidence', 0.0)
            
            if p_up == 0.5 and exp_ret == 0.0 and confidence == 0.0:
                issues.append(f"{h}: Flat 50/0/0 symptoms detected")
            elif p_up == 0.5:
                issues.append(f"{h}: Probability stuck at 50%")
            elif exp_ret == 0.0:
                issues.append(f"{h}: Expected return is zero")
            elif confidence == 0.0:
                issues.append(f"{h}: Confidence is zero")
    
    if issues:
        print("  ❌ Issues found:")
        for issue in issues:
            print(f"    - {issue}")
    else:
        print("  ✅ All predictions look healthy - no flat 50/0/0 symptoms!")
    
    print("\n=== TEST COMPLETE ===")

if __name__ == "__main__":
    test_critical_fixes()