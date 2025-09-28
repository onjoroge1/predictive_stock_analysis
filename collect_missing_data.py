#!/usr/bin/env python3
"""
Helper script to collect missing data for the stock prediction system.
"""

import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta

def collect_price_data(symbol, start_date, end_date):
    """
    Collect price data for a symbol.
    
    Args:
        symbol: Stock symbol (e.g., 'NVDA')
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
    
    Returns:
        DataFrame with columns: ['open', 'high', 'low', 'close', 'volume']
    """
    # TODO: Implement your data collection logic here
    # This is a placeholder - replace with your actual data source
    
    print(f"Collecting price data for {symbol} from {start_date} to {end_date}")
    
    # Example using yfinance (uncomment if you have it installed)
    # import yfinance as yf
    # ticker = yf.Ticker(symbol)
    # df = ticker.history(start=start_date, end=end_date)
    # return df[['Open', 'High', 'Low', 'Close', 'Volume']]
    
    # Placeholder data
    dates = pd.date_range(start_date, end_date, freq='D')
    df = pd.DataFrame({
        'open': [100.0] * len(dates),
        'high': [101.0] * len(dates),
        'low': [99.0] * len(dates),
        'close': [100.5] * len(dates),
        'volume': [1000000] * len(dates)
    }, index=dates)
    
    return df

def collect_fundamental_data(symbol):
    """
    Collect fundamental data for a symbol.
    
    Args:
        symbol: Stock symbol
    
    Returns:
        Dictionary with fundamental metrics
    """
    # TODO: Implement your fundamental data collection logic here
    
    print(f"Collecting fundamental data for {symbol}")
    
    # Placeholder data
    fundamentals = {
        "market_cap": "2000000000000",
        "pe_ratio": "45.2",
        "peg_ratio": "1.8",
        "dividend_yield": "0.001",
        "eps": "12.5",
        "revenue_ttm": "60000000000",
        "profit_margin": "0.35",
        "52_week_high": "950.0",
        "52_week_low": "400.0",
        "beta": "1.5",
        "sector": "TECHNOLOGY",
        "industry": "SEMICONDUCTORS"
    }
    
    return fundamentals

def collect_news_data(symbol, date):
    """
    Collect news data for a symbol on a specific date.
    
    Args:
        symbol: Stock symbol
        date: Date (YYYY-MM-DD)
    
    Returns:
        List of news items
    """
    # TODO: Implement your news data collection logic here
    
    print(f"Collecting news data for {symbol} on {date}")
    
    # Placeholder data
    news_items = [
        {
            "id": f"news-{symbol}-001",
            "asof": date,
            "ts": f"{date.replace('-', '')}T120000",
            "symbol": symbol,
            "src": "Manual",
            "headline": f"{symbol} Reports Strong Earnings",
            "snippet": f"{symbol} reported better than expected earnings...",
            "tags": ["Technology", "Earnings"],
            "sentiment": 0.8,
            "url": "https://example.com"
        }
    ]
    
    return news_items

def main():
    """Main function to collect missing data."""
    print("🔧 Data Collection Helper")
    print("=" * 30)
    
    # Missing symbols
    missing_symbols = ['NVDA', 'AMZN', 'META']
    
    # Create directories
    Path('data/raw').mkdir(parents=True, exist_ok=True)
    Path('news/parsed/2025-09-27').mkdir(parents=True, exist_ok=True)
    
    for symbol in missing_symbols:
        print(f"\nProcessing {symbol}...")
        
        # Collect price data
        try:
            price_df = collect_price_data(symbol, '2023-01-01', '2025-09-27')
            price_df.to_parquet(f'data/raw/{symbol}_1day.parquet')
            print(f"  ✅ Price data saved: {len(price_df)} rows")
        except Exception as e:
            print(f"  ❌ Error collecting price data: {e}")
        
        # Collect fundamental data
        try:
            fundamentals = collect_fundamental_data(symbol)
            with open(f'news/parsed/2025-09-27/{symbol}_fundamentals.json', 'w') as f:
                json.dump(fundamentals, f, indent=2)
            print(f"  ✅ Fundamental data saved")
        except Exception as e:
            print(f"  ❌ Error collecting fundamental data: {e}")
        
        # Collect news data
        try:
            news_items = collect_news_data(symbol, '2025-09-27')
            with open(f'news/parsed/2025-09-27/{symbol}.jsonl', 'w') as f:
                for item in news_items:
                    f.write(json.dumps(item) + '\n')
            print(f"  ✅ News data saved: {len(news_items)} items")
        except Exception as e:
            print(f"  ❌ Error collecting news data: {e}")
    
    print("\n✅ Data collection completed!")
    print("\nNext steps:")
    print("1. Replace placeholder data with real data from your source")
    print("2. Run validation script to check data quality")
    print("3. Test the system with new data")

if __name__ == '__main__':
    main()
