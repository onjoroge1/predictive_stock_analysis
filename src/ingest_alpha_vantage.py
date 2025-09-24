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
    return r.json()

def normalize(item, symbol, asof):
    """Normalize news item to standard format."""
    ts = item.get("time_published") or item.get("time_release")
    headline = item.get("title") or item.get("headline")
    snippet = item.get("summary") or ""
    url = item.get("url")
    sent = item.get("overall_sentiment_score")
    topics = [t.get("topic") for t in item.get("topics", []) if isinstance(t, dict)]
    _id = f"av-{asof}-{symbol}-{abs(hash((ts, headline))) % 10_000_000}"
    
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

def ingest_daily(asof: str, symbols: list[str], out_dir="news/parsed"):
    """Ingest daily news for symbols and write to JSONL files."""
    start = f"{asof}T00:00:00"
    end = f"{asof}T23:59:00"
    
    # Process in batches of 3 to respect API limits
    batches = [symbols[i:i+3] for i in range(0, len(symbols), 3)]
    per_sym = {s: [] for s in symbols}
    
    for b in batches:
        try:
            data = fetch_news_sentiment(b, start, end)
            for item in data.get("feed", []):
                # Map news to relevant symbols
                got = [t.get("ticker") for t in item.get("ticker_sentiment", []) 
                       if isinstance(t, dict)]
                for s in set(got).intersection(symbols):
                    per_sym[s].append(normalize(item, s, asof))
            
            # Rate limit protection
            time.sleep(13)
            
        except Exception as e:
            logger.error(f"Error fetching news for batch {b}: {e}")
    
    # Write to files
    for s, arr in per_sym.items():
        if arr:
            write_jsonl(arr, f"{out_dir}/{asof}/{s}.jsonl")
            logger.info(f"Wrote {len(arr)} news items for {s}")
        else:
            logger.warning(f"No news items found for {s}")
    
    return per_sym

if __name__ == "__main__":
    # Example usage
    symbols = ["AAPL", "MSFT", "UBER", "GOOGL", "TSLA"]
    asof = dt.date.today().strftime("%Y-%m-%d")
    result = ingest_daily(asof, symbols)
    print(f"Ingested news for {asof}: {sum(len(arr) for arr in result.values())} total items")