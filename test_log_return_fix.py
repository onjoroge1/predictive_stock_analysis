#!/usr/bin/env python3
"""
Test the corrected log-return handling in prediction service.
"""

from src.prediction_service import get_prediction_service

def test_log_return_fix():
    """Test the corrected log-return handling."""
    print("=== CORRECTED LOG-RETURN HANDLING TEST ===")
    
    svc = get_prediction_service()
    res = svc.get_live_predictions('AAPL', fresh_data=False)
    
    print(f"Current Price: ${res['current_price']:.2f}")
    print()
    
    for h, p in res['predictions'].items():
        if isinstance(p, dict):
            print(f"{h}:")
            print(f"  P(up)={p.get('probability_up', 0.5):.3f}")
            print(f"  Expected Return={p.get('expected_return', 0.0):.4f} ({p.get('expected_return', 0.0)*100:.2f}%)")
            print(f"  Predicted Price=${p.get('predicted_price', res['current_price']):.2f}")
            print(f"  Return Bands: {p.get('ret_p10', 0.0):.4f}/{p.get('ret_p50', 0.0):.4f}/{p.get('ret_p90', 0.0):.4f}")
            print(f"  Price Bands: ${p.get('band_p10', p.get('predicted_price', res['current_price'])):.2f}/${p.get('band_p50', p.get('predicted_price', res['current_price'])):.2f}/${p.get('band_p90', p.get('predicted_price', res['current_price'])):.2f}")
            print(f"  Confidence: {p.get('confidence', 0.0):.3f}")
            print()
        else:
            print(f"{h}: {p} (not a prediction dict)")

if __name__ == "__main__":
    test_log_return_fix()
