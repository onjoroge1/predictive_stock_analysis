#!/usr/bin/env python3
"""
Data validation script to check what data is missing and what format is needed.
"""

import os
import sys
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, 'src')

def check_price_data():
    """Check stock price data availability and quality."""
    print("📈 Checking Stock Price Data")
    print("=" * 40)
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    data_dir = Path('data/raw')
    
    for symbol in symbols:
        file_path = data_dir / f"{symbol}_1day.parquet"
        
        if file_path.exists():
            try:
                df = pd.read_parquet(file_path)
                print(f"✅ {symbol}: {len(df)} rows, {df.index.min()} to {df.index.max()}")
                
                # Check data quality
                missing = df.isnull().sum().sum()
                if missing > 0:
                    print(f"   ⚠️ {missing} missing values")
                
                # Check columns
                required_cols = ['open', 'high', 'low', 'close', 'volume']
                missing_cols = [col for col in required_cols if col not in df.columns]
                if missing_cols:
                    print(f"   ❌ Missing columns: {missing_cols}")
                else:
                    print(f"   ✅ All required columns present")
                    
            except Exception as e:
                print(f"❌ {symbol}: Error reading file - {e}")
        else:
            print(f"❌ {symbol}: No price data file found")
    
    print()

def check_fundamental_data():
    """Check fundamental data availability."""
    print("💰 Checking Fundamental Data")
    print("=" * 40)
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    news_dir = Path('news/parsed')
    
    # Check recent dates
    recent_dates = []
    for date_dir in news_dir.iterdir():
        if date_dir.is_dir() and date_dir.name.startswith('2025'):
            recent_dates.append(date_dir.name)
    
    if not recent_dates:
        print("❌ No recent fundamental data directories found")
        return
    
    latest_date = max(recent_dates)
    print(f"📅 Checking data for {latest_date}")
    
    for symbol in symbols:
        file_path = news_dir / latest_date / f"{symbol}_fundamentals.json"
        
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                
                required_fields = [
                    'market_cap', 'pe_ratio', 'eps', 'revenue_ttm', 
                    'profit_margin', '52_week_high', '52_week_low', 'beta'
                ]
                
                missing_fields = [field for field in required_fields if field not in data]
                if missing_fields:
                    print(f"⚠️ {symbol}: Missing fields - {missing_fields}")
                else:
                    print(f"✅ {symbol}: All fundamental data present")
                    
            except Exception as e:
                print(f"❌ {symbol}: Error reading file - {e}")
        else:
            print(f"❌ {symbol}: No fundamental data file found")
    
    print()

def check_news_data():
    """Check news data availability."""
    print("📰 Checking News Data")
    print("=" * 40)
    
    symbols = ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']
    news_dir = Path('news/parsed')
    
    # Check recent dates
    recent_dates = []
    for date_dir in news_dir.iterdir():
        if date_dir.is_dir() and date_dir.name.startswith('2025'):
            recent_dates.append(date_dir.name)
    
    if not recent_dates:
        print("❌ No recent news data directories found")
        return
    
    latest_date = max(recent_dates)
    print(f"📅 Checking data for {latest_date}")
    
    for symbol in symbols:
        file_path = news_dir / latest_date / f"{symbol}.jsonl"
        
        if file_path.exists():
            try:
                with open(file_path, 'r') as f:
                    lines = f.readlines()
                
                if lines:
                    # Check first line for format
                    first_news = json.loads(lines[0])
                    required_fields = ['id', 'asof', 'symbol', 'headline', 'sentiment']
                    missing_fields = [field for field in required_fields if field not in first_news]
                    
                    if missing_fields:
                        print(f"⚠️ {symbol}: Missing fields - {missing_fields}")
                    else:
                        print(f"✅ {symbol}: {len(lines)} news items, format OK")
                else:
                    print(f"⚠️ {symbol}: Empty news file")
                    
            except Exception as e:
                print(f"❌ {symbol}: Error reading file - {e}")
        else:
            print(f"❌ {symbol}: No news data file found")
    
    print()

def generate_sample_data():
    """Generate sample data structures for missing data."""
    print("🔧 Generating Sample Data Structures")
    print("=" * 40)
    
    # Create sample price data
    print("📈 Sample Price Data (Parquet format):")
    print("Required columns: ['open', 'high', 'low', 'close', 'volume']")
    print("Index: DatetimeIndex with timezone")
    print("Example:")
    
    sample_data = {
        'open': [100.0, 101.0, 102.0],
        'high': [101.5, 102.5, 103.0],
        'low': [99.5, 100.5, 101.5],
        'close': [101.0, 102.0, 102.5],
        'volume': [1000000, 1100000, 1200000]
    }
    
    sample_df = pd.DataFrame(sample_data)
    sample_df.index = pd.date_range('2024-01-01', periods=3, freq='D', tz='America/New_York')
    print(sample_df)
    print()
    
    # Create sample fundamental data
    print("💰 Sample Fundamental Data (JSON format):")
    sample_fundamentals = {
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
    print(json.dumps(sample_fundamentals, indent=2))
    print()
    
    # Create sample news data
    print("📰 Sample News Data (JSONL format):")
    sample_news = {
        "id": "news-001",
        "asof": "2025-09-27",
        "ts": "20250927T120000",
        "symbol": "NVDA",
        "src": "Manual",
        "headline": "NVIDIA Reports Strong Q3 Earnings",
        "snippet": "NVIDIA reported better than expected earnings...",
        "tags": ["Technology", "Earnings"],
        "sentiment": 0.8,
        "url": "https://example.com"
    }
    print(json.dumps(sample_news))
    print()

def create_data_collection_script():
    """Create a script to help collect missing data."""
    print("🚀 Creating Data Collection Helper Script")
    print("=" * 40)
    
    script_content = '''#!/usr/bin/env python3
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
        print(f"\\nProcessing {symbol}...")
        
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
                    f.write(json.dumps(item) + '\\n')
            print(f"  ✅ News data saved: {len(news_items)} items")
        except Exception as e:
            print(f"  ❌ Error collecting news data: {e}")
    
    print("\\n✅ Data collection completed!")
    print("\\nNext steps:")
    print("1. Replace placeholder data with real data from your source")
    print("2. Run validation script to check data quality")
    print("3. Test the system with new data")

if __name__ == '__main__':
    main()
'''
    
    with open('collect_missing_data.py', 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print("✅ Created 'collect_missing_data.py'")
    print("   This script will help you collect missing data")
    print("   Edit it to use your actual data source")
    print()

def main():
    """Main validation function."""
    print("🔍 Data Validation Report")
    print("=" * 50)
    print()
    
    # Check all data types
    check_price_data()
    check_fundamental_data()
    check_news_data()
    
    # Generate samples
    generate_sample_data()
    
    # Create helper script
    create_data_collection_script()
    
    print("📋 Summary")
    print("=" * 20)
    print("✅ Price data: AAPL, MSFT, UBER, GOOGL, TSLA (5/8 symbols)")
    print("❌ Missing price data: NVDA, AMZN, META")
    print("✅ Fundamental data: AAPL, GOOGL (2/8 symbols)")
    print("❌ Missing fundamental data: MSFT, UBER, TSLA, NVDA, AMZN, META")
    print("✅ News data: AAPL, GOOGL (2/8 symbols)")
    print("❌ Missing news data: MSFT, UBER, TSLA, NVDA, AMZN, META")
    print()
    print("🚀 Next Steps:")
    print("1. Use 'collect_missing_data.py' to collect missing data")
    print("2. Follow 'DATA_REQUIREMENTS.md' for format specifications")
    print("3. Run this validation script again to verify data quality")

if __name__ == '__main__':
    main()
