#!/usr/bin/env python3
"""
Refresh all symbol data to ensure freshness.
"""

import os
import requests
import pandas as pd
import time
from pathlib import Path
from datetime import datetime, timedelta

TWELVE_DATA_API_KEY = 'd8b0080294784a85aca93e4ebfafdc65'
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"

def collect_symbol_data(symbol, days=730):
    """Collect data for a single symbol using Twelve Data API."""
    print(f"📊 Collecting data for {symbol}...")
    
    # Calculate start date
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    
    params = {
        "symbol": symbol,
        "interval": "1day",
        "start_date": start_date.strftime('%Y-%m-%d'),
        "end_date": end_date.strftime('%Y-%m-%d'),
        "apikey": TWELVE_DATA_API_KEY,
    }
    
    try:
        response = requests.get(TWELVE_DATA_URL, params=params, timeout=30)
        
        if response.status_code != 200:
            print(f"❌ HTTP Error {response.status_code}")
            return False
            
        data = response.json()
        
        if "status" in data and data["status"] == "error":
            print(f"❌ API Error: {data.get('message', 'Unknown error')}")
            return False
        
        if "values" not in data:
            print(f"❌ No data found. Response: {data}")
            return False
        
        # Convert to DataFrame
        records = []
        for item in data["values"]:
            records.append({
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item["volume"])
            })
        
        df = pd.DataFrame(records)
        
        # Set datetime index
        df.index = pd.to_datetime([item["datetime"] for item in data["values"]])
        df.index.name = "date"
        
        # Sort by date
        df = df.sort_index()
        
        # Save to parquet
        output_path = Path(f"data/raw/{symbol}_1day.parquet")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path)
        
        print(f"✅ Saved {len(df)} rows to {output_path}")
        print(f"   Date range: {df.index[0]} to {df.index[-1]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error collecting {symbol}: {e}")
        return False

def main():
    """Main function."""
    print("🔄 Refreshing all symbol data")
    print("=" * 50)
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    success_count = 0
    
    for i, symbol in enumerate(symbols):
        print(f"\n--- Symbol {i+1}/{len(symbols)}: {symbol} ---")
        
        success = collect_symbol_data(symbol)
        
        if success:
            success_count += 1
            print(f"✅ {symbol} data refreshed successfully")
        else:
            print(f"❌ Failed to refresh {symbol}")
        
        # Rate limiting - wait between calls
        if i < len(symbols) - 1:
            print("⏳ Waiting 3 seconds for rate limit...")
            time.sleep(3)
    
    print("\n" + "=" * 50)
    print(f"✅ Data refresh completed: {success_count}/{len(symbols)} symbols successful")
    
    if success_count > 0:
        print("\nNext steps:")
        print("1. Run: python daily_health_check.py")
        print("2. Test dashboard: streamlit run app.py")

if __name__ == '__main__':
    main()
