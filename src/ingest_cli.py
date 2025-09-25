#!/usr/bin/env python3
"""
CLI tool for daily news ingestion from Alpha Vantage.
Usage: python -m src.ingest_cli [--asof YYYY-MM-DD] [--symbols SYM1,SYM2,...]
"""

import argparse
import datetime as dt
import logging
from src.ingest_alpha_vantage import ingest_daily

def main():
    parser = argparse.ArgumentParser(description="Daily news ingestion from Alpha Vantage")
    parser.add_argument("--asof", default=dt.date.today().isoformat(), 
                       help="Date in YYYY-MM-DD format (default: today)")
    parser.add_argument("--symbols", default="AAPL,MSFT,UBER,GOOGL,TSLA",
                       help="Comma-separated symbols (default: AAPL,MSFT,UBER,GOOGL,TSLA)")
    parser.add_argument("--out-dir", default="news/parsed",
                       help="Output directory for JSONL files")
    parser.add_argument("--no-fundamentals", action="store_true",
                       help="Skip fetching fundamental data")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    symbols = [s.strip().upper() for s in args.symbols.split(",")]
    
    print(f"Ingesting news for {len(symbols)} symbols on {args.asof}")
    print(f"Symbols: {', '.join(symbols)}")
    
    try:
        include_fundamentals = not args.no_fundamentals
        result = ingest_daily(args.asof, symbols, args.out_dir, include_fundamentals)
        
        # Handle the new return format
        if isinstance(result, dict) and "news" in result:
            news_data = result["news"]
            fund_data = result.get("fundamentals", {})
        else:
            # Backward compatibility
            news_data = result
            fund_data = {}
            
        total_items = sum(len(items) for items in news_data.values())
        print(f"✅ Success! Ingested {total_items} total news items")
        
        for symbol, items in news_data.items():
            print(f"  {symbol}: {len(items)} news items")
            
        if fund_data:
            print(f"📊 Fundamental data:")
            for symbol, data in fund_data.items():
                pe = data.get('pe_ratio', 'N/A')
                sector = data.get('sector', 'N/A')
                print(f"  {symbol}: PE={pe}, Sector={sector}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())