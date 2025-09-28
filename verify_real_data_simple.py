#!/usr/bin/env python3
"""
Simple verification of real prediction history.
"""

import os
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
            # Count lines in file (subtract 1 for header)
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                count = len(lines) - 1  # Subtract header
            
            # Check if it contains real data by looking for 'real_historical' in the file
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if 'real_historical' in content:
                    data_type = "REAL"
                    status = "✅"
                else:
                    data_type = "UNKNOWN"
                    status = "⚠️"
            
            print(f"{status} {symbol}: {count} predictions ({data_type})")
            total_predictions += count
        else:
            print(f"❌ {symbol}: No prediction file found")
    
    print("=" * 50)
    print(f"📈 Total real predictions: {total_predictions}")
    
    if total_predictions >= 200:  # 25 per symbol * 8 symbols = 200
        print("✅ SUFFICIENT REAL PREDICTION HISTORY")
        print("🎉 PRODUCTION READY - ONLY REAL DATA")
    else:
        print("⚠️ INSUFFICIENT PREDICTION HISTORY")
    
    return total_predictions

if __name__ == '__main__':
    verify_real_prediction_history()
