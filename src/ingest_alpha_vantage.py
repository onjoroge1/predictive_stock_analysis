"""
Alpha Vantage news ingestion and normalization.
"""

import os
import time
import json
import pathlib
import datetime as dt
import requests
import logging
import hashlib

logger = logging.getLogger(__name__)

API = "https://www.alphavantage.co/query"
KEY = os.getenv("ALPHAVANTAGE_API_KEY")

def _fmt_iso(ts): 
    """Convert ISO timestamp to Alpha Vantage format: 20250924T0000"""
    t = dt.datetime.fromisoformat(ts.replace("Z",""))
    return t.strftime("%Y%m%dT%H%M")

def fetch_news_sentiment(tickers, start_iso, end_iso, sort="LATEST", limit=200):
    """Fetch news sentiment data from Alpha Vantage API."""
    if not KEY:
        raise ValueError("ALPHAVANTAGE_API_KEY environment variable not set")
        
    # Suppress urllib3 DEBUG logs to prevent API key leakage
    logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
    
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ",".join(tickers),
        "time_from": _fmt_iso(start_iso),
        "time_to": _fmt_iso(end_iso),
        "sort": sort,
        "limit": str(limit),
        "apikey": KEY
    }
    
    logger.info(f"Fetching news for {tickers} from {start_iso} to {end_iso}")
    r = requests.get(API, params=params, timeout=30)
    r.raise_for_status()
    
    data = r.json()
    
    # Check for Alpha Vantage rate limit messages
    if "Note" in data or "Information" in data:
        error_msg = data.get("Note") or data.get("Information", "Rate limited")
        logger.warning(f"Alpha Vantage throttling: {error_msg}")
        # Return empty result for throttled requests
        return {"feed": []}
    
    return data

def normalize(item, symbol, asof):
    """Normalize news item to standard format."""
    ts = item.get("time_published") or item.get("time_release")
    headline = item.get("title") or item.get("headline")
    snippet = item.get("summary") or ""
    url = item.get("url") or ""
    sent = item.get("overall_sentiment_score")
    topics = [t.get("topic") for t in item.get("topics", []) if isinstance(t, dict)]
    
    # Create deterministic ID using SHA1
    id_content = f"{url}|{ts}|{headline}|{symbol}"
    _id = f"av-{hashlib.sha1(id_content.encode()).hexdigest()[:12]}"
    
    return {
        "id": _id,
        "asof": asof,
        "ts": ts,
        "symbol": symbol,
        "src": "AlphaVantage",
        "headline": headline,
        "snippet": snippet,
        "tags": topics,
        "sentiment": sent,
        "url": url
    }

def write_jsonl(items, path):
    """Write items to JSONL file."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")

def fetch_fundamentals(symbol: str):
    """Fetch fundamental data for a symbol from Alpha Vantage."""
    if not KEY:
        return {}
        
    # Suppress logging to prevent key leakage
    logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
    
    try:
        # Company Overview
        params = {
            "function": "OVERVIEW",
            "symbol": symbol,
            "apikey": KEY
        }
        
        r = requests.get(API, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        
        # Check for throttling
        if "Note" in data or "Information" in data:
            logger.warning(f"Alpha Vantage throttled fundamental data for {symbol}")
            return {}
        
        # Extract key metrics
        fundamentals = {
            "market_cap": data.get("MarketCapitalization", "N/A"),
            "pe_ratio": data.get("PERatio", "N/A"),
            "peg_ratio": data.get("PEGRatio", "N/A"),
            "dividend_yield": data.get("DividendYield", "N/A"),
            "eps": data.get("EPS", "N/A"),
            "revenue_ttm": data.get("RevenueTTM", "N/A"),
            "profit_margin": data.get("ProfitMargin", "N/A"),
            "52_week_high": data.get("52WeekHigh", "N/A"),
            "52_week_low": data.get("52WeekLow", "N/A"),
            "beta": data.get("Beta", "N/A"),
            "sector": data.get("Sector", "N/A"),
            "industry": data.get("Industry", "N/A")
        }
        
        logger.info(f"Fetched fundamental data for {symbol}")
        return fundamentals
        
    except Exception as e:
        logger.error(f"Error fetching fundamental data for {symbol}: {e}")
        return {}

def ingest_daily(asof: str, symbols: list[str], out_dir="news/parsed", include_fundamentals=True):
    """Ingest daily news for symbols and write to JSONL files."""
    start = f"{asof}T00:00:00"
    end = f"{asof}T23:59:00"
    
    # Check for cached data
    cache_file = pathlib.Path(f"news/raw/{asof}.json")
    if cache_file.exists():
        logger.info(f"Using cached data from {cache_file}")
        try:
            with cache_file.open('r') as f:
                cached_data = json.load(f)
            return _process_cached_data(cached_data, symbols, asof, out_dir, include_fundamentals)
        except Exception as e:
            logger.warning(f"Failed to load cache, fetching fresh data: {e}")
    
    # Process in batches of 3 to respect API limits
    batches = [symbols[i:i+3] for i in range(0, len(symbols), 3)]
    per_sym = {s: [] for s in symbols}
    all_data = []
    
    # Track IDs to deduplicate across batches
    seen_ids = set()
    
    for b in batches:
        try:
            data = fetch_news_sentiment(b, start, end)
            all_data.append(data)
            
            for item in data.get("feed", []):
                # Map news to relevant symbols
                got = [t.get("ticker") for t in item.get("ticker_sentiment", []) 
                       if isinstance(t, dict)]
                for s in set(got).intersection(symbols):
                    normalized = normalize(item, s, asof)
                    # Deduplicate by ID
                    if normalized["id"] not in seen_ids:
                        per_sym[s].append(normalized)
                        seen_ids.add(normalized["id"])
            
            # Rate limit protection
            time.sleep(13)
            
        except Exception as e:
            logger.error(f"Error fetching news for batch {b}: {e}")
    
    # Cache the raw data
    if all_data:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open('w') as f:
            json.dump(all_data, f)
        logger.info(f"Cached raw data to {cache_file}")
    
    # Write to files
    for s, arr in per_sym.items():
        if arr:
            write_jsonl(arr, f"{out_dir}/{asof}/{s}.jsonl")
            logger.info(f"Wrote {len(arr)} news items for {s}")
        else:
            # Create empty file for symbols with no news
            empty_path = f"{out_dir}/{asof}/{s}.jsonl"
            pathlib.Path(empty_path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(empty_path).touch()
            logger.warning(f"No news items found for {s}, created empty file")
    
    # Fetch fundamental data if requested
    fundamentals = {}
    if include_fundamentals:
        for symbol in symbols:
            fundamental_data = fetch_fundamentals(symbol)
            if fundamental_data:
                fundamentals[symbol] = fundamental_data
                # Save to file
                fund_file = pathlib.Path(f"{out_dir}/{asof}/{symbol}_fundamentals.json")
                fund_file.parent.mkdir(parents=True, exist_ok=True)
                with fund_file.open('w') as f:
                    json.dump(fundamental_data, f, indent=2)
                logger.info(f"Saved fundamental data for {symbol}")
            
            # Rate limit between fundamental requests
            time.sleep(2)
    
    return {"news": per_sym, "fundamentals": fundamentals}

def _process_cached_data(cached_data, symbols, asof, out_dir, include_fundamentals=True):
    """Process cached API data."""
    per_sym = {s: [] for s in symbols}
    
    for data in cached_data:
        for item in data.get("feed", []):
            got = [t.get("ticker") for t in item.get("ticker_sentiment", []) 
                   if isinstance(t, dict)]
            for s in set(got).intersection(symbols):
                per_sym[s].append(normalize(item, s, asof))
    
    # Write to files
    for s, arr in per_sym.items():
        if arr:
            write_jsonl(arr, f"{out_dir}/{asof}/{s}.jsonl")
            logger.info(f"Wrote {len(arr)} news items for {s} from cache")
        else:
            empty_path = f"{out_dir}/{asof}/{s}.jsonl"
            pathlib.Path(empty_path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(empty_path).touch()
            logger.warning(f"No cached news for {s}, created empty file")
    
    # Fetch fundamental data if requested (always fetch fresh)
    fundamentals = {}
    if include_fundamentals:
        for symbol in symbols:
            fundamental_data = fetch_fundamentals(symbol)
            if fundamental_data:
                fundamentals[symbol] = fundamental_data
                # Save to file
                fund_file = pathlib.Path(f"{out_dir}/{asof}/{symbol}_fundamentals.json")
                fund_file.parent.mkdir(parents=True, exist_ok=True)
                with fund_file.open('w') as f:
                    json.dump(fundamental_data, f, indent=2)
                logger.info(f"Saved fundamental data for {symbol}")
            
            # Rate limit between fundamental requests
            time.sleep(2)
    
    return {"news": per_sym, "fundamentals": fundamentals}

if __name__ == "__main__":
    # Example usage
    symbols = ["AAPL", "MSFT", "UBER", "GOOGL", "TSLA"]
    asof = dt.date.today().strftime("%Y-%m-%d")
    result = ingest_daily(asof, symbols)
    print(f"Ingested news for {asof}: {sum(len(arr) for arr in result.values())} total items")