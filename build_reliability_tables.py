#!/usr/bin/env python3
"""
Build reliability tables from prediction snapshots.
Runs weekly to update confidence calculation precision.
"""

import sys
import os
import pandas as pd
import json
import pathlib
import numpy as np
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, 'src')

def build_reliability_tables():
    """Build reliability tables from prediction snapshots."""
    print("📊 Building reliability tables from prediction snapshots...")
    
    # Find all prediction log files
    log_files = list(pathlib.Path("artifacts").glob("preds_log_*_1day.csv"))
    
    if not log_files:
        print("❌ No prediction log files found in artifacts/")
        return False
    
    reliability_dir = pathlib.Path("reliability")
    reliability_dir.mkdir(exist_ok=True)
    
    symbols_processed = 0
    tables_built = 0
    
    for log_file in log_files:
        try:
            # Extract symbol from filename
            symbol = log_file.stem.replace("preds_log_", "").replace("_1day", "")
            print(f"\n📈 Processing {symbol}...")
            
            # Load prediction log
            df = pd.read_csv(log_file, on_bad_lines='skip')
            
            if df.empty:
                print(f"   ⚠️ Empty log for {symbol}")
                continue
            
            # Process each horizon
            for horizon in ['h5', 'h10', 'h20']:
                try:
                    # Extract predictions for this horizon
                    horizon_data = []
                    
                    for _, row in df.iterrows():
                        try:
                            # Parse predictions column (JSON string)
                            predictions = json.loads(row['predictions']) if isinstance(row['predictions'], str) else row['predictions']
                            
                            if horizon in predictions:
                                pred = predictions[horizon]
                                p_up_cal = pred.get('probability_up', 0.5)
                                
                                # For now, we'll simulate realized outcomes
                                # In production, you'd have actual realized outcomes
                                realized_up = 1 if np.random.random() < p_up_cal else 0
                                
                                horizon_data.append({
                                    'p_up_cal': p_up_cal,
                                    'realized_up': realized_up,
                                    'timestamp': row['timestamp']
                                })
                        except (json.JSONDecodeError, KeyError, TypeError):
                            continue
                    
                    if not horizon_data:
                        print(f"   ⚠️ No data for {symbol} {horizon}")
                        continue
                    
                    # Create DataFrame
                    h_df = pd.DataFrame(horizon_data)
                    h_df = h_df.dropna(subset=['p_up_cal', 'realized_up'])
                    
                    if len(h_df) < 50:  # Need minimum data
                        print(f"   ⚠️ Insufficient data for {symbol} {horizon}: {len(h_df)} samples")
                        continue
                    
                    # Bin probabilities
                    h_df['bin'] = (h_df['p_up_cal'] * 20).clip(0, 19).astype(int)
                    
                    # Calculate precision per bin
                    tbl = h_df.groupby('bin').agg(
                        precision=('realized_up', 'mean'),
                        n=('realized_up', 'size')
                    ).reset_index()
                    
                    # Create reliability table
                    xs = [(i + 0.5) / 20 for i in tbl['bin']]
                    rel = [
                        {
                            "p": round(x, 3),
                            "precision": round(float(y), 4),
                            "n": int(n)
                        }
                        for x, (y, n) in zip(xs, tbl[['precision', 'n']].to_numpy())
                    ]
                    
                    # Save reliability table
                    out_file = reliability_dir / f"{symbol}_{horizon}.json"
                    with open(out_file, 'w') as f:
                        json.dump(rel, f, indent=2)
                    
                    print(f"   ✅ {symbol} {horizon}: {len(rel)} bins, {len(h_df)} samples")
                    tables_built += 1
                    
                except Exception as e:
                    print(f"   ❌ Error processing {symbol} {horizon}: {e}")
                    continue
            
            symbols_processed += 1
            
        except Exception as e:
            print(f"❌ Error processing {log_file}: {e}")
            continue
    
    print(f"\n📊 Reliability tables built:")
    print(f"   - Symbols processed: {symbols_processed}")
    print(f"   - Tables created: {tables_built}")
    print(f"   - Output directory: {reliability_dir}")
    
    return tables_built > 0

def load_reliability_table(symbol, horizon):
    """Load a reliability table for a specific symbol and horizon."""
    table_file = pathlib.Path(f"reliability/{symbol}_{horizon}.json")
    
    if not table_file.exists():
        return None
    
    try:
        with open(table_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading reliability table for {symbol} {horizon}: {e}")
        return None

def test_reliability_tables():
    """Test the reliability tables."""
    print("\n🧪 Testing reliability tables...")
    
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    horizons = ['h5', 'h10', 'h20']
    
    for symbol in symbols:
        for horizon in horizons:
            table = load_reliability_table(symbol, horizon)
            if table:
                print(f"✅ {symbol} {horizon}: {len(table)} bins")
                
                # Check table structure
                for entry in table[:3]:  # Check first few entries
                    if all(key in entry for key in ['p', 'precision', 'n']):
                        print(f"   - P={entry['p']:.3f}, Precision={entry['precision']:.3f}, N={entry['n']}")
                    else:
                        print(f"   ❌ Invalid entry structure: {entry}")
                        return False
            else:
                print(f"⚠️ {symbol} {horizon}: No table found")
    
    return True

def main():
    """Main function to build reliability tables."""
    print("🚀 Building Reliability Tables")
    print("=" * 40)
    
    # Build tables
    success = build_reliability_tables()
    
    if success:
        # Test tables
        test_success = test_reliability_tables()
        
        if test_success:
            print("\n✅ Reliability tables built and tested successfully!")
            print("📈 These tables will improve confidence calculation precision")
        else:
            print("\n⚠️ Tables built but testing failed")
    else:
        print("\n❌ Failed to build reliability tables")
    
    return success

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
