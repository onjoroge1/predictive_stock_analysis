#!/usr/bin/env python3
"""
Test Alpha Vantage API and collect real stock data.
"""

import os
import requests
import pandas as pd
import time
from pathlib import Path

API_KEY = '72DM7LYADDK94EMB'
AV_URL = "https://www.alphavantage.co/query"

def test_api():
    """Test API connection with a simple call."""
    print("🔍 Testing Alpha Vantage API...")
    
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": "AAPL",
        "outputsize": "compact",
        "datatype": "json",
        "apikey": API_KEY,
    }
    
    try:
        response = requests.get(AV_URL, params=params, timeout=30)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response keys: {list(data.keys())}")
            
            if "Note" in data:
                print(f"⚠️ API Note: {data['Note']}")
                return False
            elif "Error Message" in data:
                print(f"❌ API Error: {data['Error Message']}")
                return False
            elif "Information" in data:
                print(f"ℹ️ API Info: {data['Information']}")
                return False
            else:
                print("✅ API working correctly")
                return True
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False

def collect_single_symbol(symbol):
    """Collect data for a single symbol with error handling."""
    print(f"\n📊 Collecting data for {symbol}...")
    
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "full",
        "datatype": "json",
        "apikey": API_KEY,
    }
    
    try:
        response = requests.get(AV_URL, params=params, timeout=30)
        
        if response.status_code != 200:
            print(f"❌ HTTP Error {response.status_code}")
            return False
            
        data = response.json()
        
        if "Note" in data:
            print(f"⚠️ Rate limited: {data['Note']}")
            return False
        elif "Error Message" in data:
            print(f"❌ Error: {data['Error Message']}")
            return False
        elif "Information" in data:
            print(f"ℹ️ Info: {data['Information']}")
            return False
        
        # Extract time series data
        time_series_key = next((k for k in data.keys() if "Time Series" in k), None)
        if not time_series_key:
            print(f"❌ No time series data found. Keys: {list(data.keys())}")
            return False
        
        # Convert to DataFrame
        records = []
        for date, row in data[time_series_key].items():
            records.append({
                "date": pd.to_datetime(date),
                "open": float(row["1. open"]),
                "high": float(row["2. high"]),
                "low": float(row["3. low"]),
                "close": float(row["4. close"]),
                "volume": float(row["6. volume"]) if "6. volume" in row else float(row.get("5. volume", 0))
            })
        
        df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
        
        # Filter to last 2 years
        cutoff_date = pd.Timestamp.now() - pd.Timedelta(days=730)
        df = df[df["date"] >= cutoff_date].reset_index(drop=True)
        
        # Save to parquet
        output_path = Path(f"data/raw/{symbol}_1day.parquet")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        
        print(f"✅ Saved {len(df)} rows to {output_path}")
        print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error collecting {symbol}: {e}")
        return False

def main():
    """Main function to collect real data."""
    print("🚀 Collecting Real Stock Data")
    print("=" * 50)
    
    # Test API first
    if not test_api():
        print("\n❌ API test failed. Please check your API key.")
        return
    
    # Collect data for missing symbols
    missing_symbols = ['NVDA', 'AMZN', 'META']
    
    print(f"\n📊 Collecting data for missing symbols: {missing_symbols}")
    print("Note: Free tier has rate limits (5 calls/minute)")
    
    for i, symbol in enumerate(missing_symbols):
        print(f"\n--- Symbol {i+1}/{len(missing_symbols)}: {symbol} ---")
        
        success = collect_single_symbol(symbol)
        
        if success:
            print(f"✅ {symbol} data collected successfully")
        else:
            print(f"❌ Failed to collect {symbol}")
        
        # Rate limiting - wait between calls
        if i < len(missing_symbols) - 1:
            print("⏳ Waiting 15 seconds for rate limit...")
            time.sleep(15)
    
    print("\n" + "=" * 50)
    print("✅ Data collection completed!")
    print("\nNext steps:")
    print("1. Run: python validate_data.py")
    print("2. Train models: python train_all_symbols.py")
    print("3. Test dashboard: streamlit run app.py")

if __name__ == '__main__':
    main()
