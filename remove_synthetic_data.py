#!/usr/bin/env python3
"""
Remove synthetic data and prepare for real data collection.
"""

import os
import shutil
from pathlib import Path

def remove_synthetic_data():
    """Remove synthetic prediction history and prepare for real data."""
    print("🧹 Removing Synthetic Data")
    print("=" * 40)
    
    # Remove synthetic prediction history files
    artifacts_dir = Path('artifacts')
    if artifacts_dir.exists():
        synthetic_files = [
            'AAPL_real_predictions.jsonl',
            'MSFT_real_predictions.jsonl', 
            'UBER_real_predictions.jsonl',
            'GOOGL_real_predictions.jsonl',
            'TSLA_real_predictions.jsonl'
        ]
        
        for file in synthetic_files:
            file_path = artifacts_dir / file
            if file_path.exists():
                file_path.unlink()
                print(f"✅ Removed {file}")
    
    # Remove any other synthetic files
    synthetic_patterns = [
        '*_real_predictions.jsonl',
        '*_backtest_metrics.json'
    ]
    
    for pattern in synthetic_patterns:
        for file in artifacts_dir.glob(pattern):
            file.unlink()
            print(f"✅ Removed {file.name}")
    
    print("\n✅ Synthetic data removed")
    print("Ready for real data collection!")

def prepare_for_real_data():
    """Prepare system for real data collection."""
    print("\n🔧 Preparing for Real Data Collection")
    print("=" * 40)
    
    # Ensure directories exist
    dirs_to_create = [
        'data/raw',
        'news/parsed/2025-09-27',
        'artifacts'
    ]
    
    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Created directory: {dir_path}")
    
    print("\n✅ System prepared for real data collection")

def main():
    """Main function."""
    print("🚀 Preparing System for Real Data")
    print("=" * 50)
    
    remove_synthetic_data()
    prepare_for_real_data()
    
    print("\n" + "=" * 50)
    print("✅ System Ready for Real Data Collection")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Get Alpha Vantage API key: https://www.alphavantage.co/support/#api-key")
    print("2. Set API key: $env:ALPHAVANTAGE_API_KEY='YOUR_KEY'")
    print("3. Run: python setup_alpha_vantage.py")
    print("4. This will collect REAL stock data and generate REAL predictions")

if __name__ == '__main__':
    main()
