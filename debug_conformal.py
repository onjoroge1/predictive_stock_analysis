#!/usr/bin/env python3
"""
Debug conformal predictor issue - why expected return is 0.0
"""

import sys
sys.path.insert(0, 'src')

from prediction_service import get_prediction_service

def debug_conformal():
    print("🔍 Debugging conformal predictor issue...")
    
    try:
        svc = get_prediction_service()
        
        # Test AAPL
        print("\n📊 AAPL Analysis:")
        models = svc.models['AAPL']
        
        for horizon in ['h5', 'h10', 'h20']:
            if horizon in models['conformal']:
                conformal_func = models['conformal'][horizon]
                ret_p10, ret_p50, ret_p90 = conformal_func()
                
                print(f"  {horizon}: ret_p10={ret_p10:.6f}, ret_p50={ret_p50:.6f}, ret_p90={ret_p90:.6f}")
                
                # Check if ret_p50 is always 0.0
                if ret_p50 == 0.0:
                    print(f"    ⚠️  Zero median return detected!")
                else:
                    print(f"    ✅ Non-zero median return: {ret_p50:.6f}")
        
        # Test MSFT
        print("\n📊 MSFT Analysis:")
        models = svc.models['MSFT']
        
        for horizon in ['h5', 'h10', 'h20']:
            if horizon in models['conformal']:
                conformal_func = models['conformal'][horizon]
                ret_p10, ret_p50, ret_p90 = conformal_func()
                
                print(f"  {horizon}: ret_p10={ret_p10:.6f}, ret_p50={ret_p50:.6f}, ret_p90={ret_p90:.6f}")
                
                if ret_p50 == 0.0:
                    print(f"    ⚠️  Zero median return detected!")
                else:
                    print(f"    ✅ Non-zero median return: {ret_p50:.6f}")
        
        # Test a prediction to see the full flow
        print("\n📈 Full Prediction Test (AAPL):")
        result = svc.get_live_predictions('AAPL', fresh_data=False)
        
        if result and 'predictions' in result:
            for horizon in ['h5', 'h10', 'h20']:
                if horizon in result['predictions']:
                    pred = result['predictions'][horizon]
                    print(f"  {horizon}:")
                    print(f"    P(Up): {pred['probability_up']:.4f}")
                    print(f"    Expected Return: {pred['expected_return']:.6f}")
                    print(f"    Predicted Price: {pred['predicted_price']:.2f}")
                    print(f"    Current Price: {result['current_price']:.2f}")
                    print(f"    Price Ratio: {pred['predicted_price'] / result['current_price']:.4f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_conformal()
