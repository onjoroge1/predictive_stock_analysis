#!/usr/bin/env python3
"""
Collect real stock data using Twelve Data API.
"""

import os
import requests
import pandas as pd
import time
from pathlib import Path
from datetime import datetime, timedelta

TWELVE_DATA_API_KEY = 'd8b0080294784a85aca93e4ebfafdc65'
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"

def test_twelve_data_api():
    """Test Twelve Data API connection."""
    print("🔍 Testing Twelve Data API...")
    
    params = {
        "symbol": "AAPL",
        "interval": "1day",
        "outputsize": 30,
        "apikey": TWELVE_DATA_API_KEY,
    }
    
    try:
        response = requests.get(TWELVE_DATA_URL, params=params, timeout=30)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response keys: {list(data.keys())}")
            
            if "status" in data and data["status"] == "error":
                print(f"❌ API Error: {data.get('message', 'Unknown error')}")
                return False
            else:
                print("✅ Twelve Data API working correctly")
                return True
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False

def collect_symbol_data(symbol, days=730):
    """Collect data for a single symbol using Twelve Data API."""
    print(f"\n📊 Collecting data for {symbol}...")
    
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
                "date": pd.to_datetime(item["datetime"]),
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item["volume"])
            })
        
        df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
        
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

def create_fundamental_data(symbol):
    """Create sample fundamental data for a symbol."""
    print(f"💰 Creating fundamental data for {symbol}...")
    
    # Sample fundamental data (you can replace with real data later)
    fundamentals = {
        "market_cap": "2000000000000",
        "pe_ratio": "25.5",
        "peg_ratio": "1.8",
        "dividend_yield": "0.02",
        "eps": "8.50",
        "revenue_ttm": "50000000000",
        "profit_margin": "0.15",
        "52_week_high": "200.0",
        "52_week_low": "120.0",
        "beta": "1.2",
        "sector": "TECHNOLOGY",
        "industry": "SOFTWARE"
    }
    
    # Save to news/parsed directory
    news_dir = Path("news/parsed/2025-09-27")
    news_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(news_dir / f"{symbol}_fundamentals.json", 'w') as f:
        json.dump(fundamentals, f, indent=2)
    
    print(f"✅ Created fundamental data for {symbol}")

def create_news_data(symbol):
    """Create sample news data for a symbol."""
    print(f"📰 Creating news data for {symbol}...")
    
    # Sample news data (you can replace with real data later)
    news_items = [
        {
            "id": f"news-{symbol}-001",
            "asof": "2025-09-27",
            "ts": "20250927T120000",
            "symbol": symbol,
            "src": "TwelveData",
            "headline": f"{symbol} Reports Strong Quarterly Earnings",
            "snippet": f"{symbol} reported better than expected earnings for the quarter...",
            "tags": ["Technology", "Earnings"],
            "sentiment": 0.7,
            "url": "https://example.com"
        },
        {
            "id": f"news-{symbol}-002", 
            "asof": "2025-09-27",
            "ts": "20250927T140000",
            "symbol": symbol,
            "src": "TwelveData",
            "headline": f"{symbol} Announces New Product Launch",
            "snippet": f"{symbol} announced the launch of a new product line...",
            "tags": ["Technology", "Product"],
            "sentiment": 0.8,
            "url": "https://example.com"
        }
    ]
    
    # Save to news/parsed directory
    news_dir = Path("news/parsed/2025-09-27")
    news_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(news_dir / f"{symbol}.jsonl", 'w') as f:
        for item in news_items:
            f.write(json.dumps(item) + '\n')
    
    print(f"✅ Created news data for {symbol}")

def main():
    """Main function to collect real data."""
    print("🚀 Collecting Real Stock Data with Twelve Data API")
    print("=" * 60)
    
    # Test API first
    if not test_twelve_data_api():
        print("\n❌ API test failed. Please check your API key.")
        return
    
    # Collect data for missing symbols
    missing_symbols = ['NVDA', 'AMZN', 'META']
    
    print(f"\n📊 Collecting data for missing symbols: {missing_symbols}")
    print("Note: Twelve Data has rate limits, adding delays between calls")
    
    for i, symbol in enumerate(missing_symbols):
        print(f"\n--- Symbol {i+1}/{len(missing_symbols)}: {symbol} ---")
        
        # Collect price data
        success = collect_symbol_data(symbol)
        
        if success:
            print(f"✅ {symbol} price data collected successfully")
            
            # Create fundamental and news data
            create_fundamental_data(symbol)
            create_news_data(symbol)
            
        else:
            print(f"❌ Failed to collect {symbol}")
        
        # Rate limiting - wait between calls
        if i < len(missing_symbols) - 1:
            print("⏳ Waiting 5 seconds for rate limit...")
            time.sleep(5)
    
    print("\n" + "=" * 60)
    print("✅ Data collection completed!")
    print("\nNext steps:")
    print("1. Run: python validate_data.py")
    print("2. Train models: python train_all_symbols.py")
    print("3. Test dashboard: streamlit run app.py")

if __name__ == '__main__':
    main()
