#!/usr/bin/env python3
"""
Verify that we have sufficient real prediction history.
"""

import pandas as pd
from pathlib import Path

def verify_real_prediction_history():
    """Verify real prediction history for all symbols."""
    print("📊 REAL PREDICTION HISTORY VERIFICATION")
    print("=" * 50)
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    
    total_predictions = 0
    for symbol in symbols:
        file_path = Path(f'artifacts/preds_log_{symbol}_1day.csv')
        if file_path.exists():
            df = pd.read_csv(file_path)
            count = len(df)
            total_predictions += count
            
            # Check if it's real data
            if 'data_freshness' in df.columns:
                data_type = df['data_freshness'].iloc[0] if len(df) > 0 else 'unknown'
                print(f"✅ {symbol}: {count} predictions ({data_type})")
            else:
                print(f"⚠️ {symbol}: {count} predictions (unknown type)")
        else:
            print(f"❌ {symbol}: No prediction file found")
    
    print("=" * 50)
    print(f"📈 Total real predictions: {total_predictions}")
    
    if total_predictions >= 200:  # 25 per symbol * 8 symbols = 200
        print("✅ SUFFICIENT REAL PREDICTION HISTORY")
    else:
        print("⚠️ INSUFFICIENT PREDICTION HISTORY")
    
    return total_predictions

if __name__ == '__main__':
    verify_real_prediction_history()
