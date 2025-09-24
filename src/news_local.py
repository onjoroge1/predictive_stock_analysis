"""
Local news file reader for normalized JSONL files.
"""

import json
import pathlib
import logging

logger = logging.getLogger(__name__)

def load_news(symbol: str, asof: str, news_dir="news/parsed"):
    """Load normalized news items for a symbol and date."""
    p = pathlib.Path(f"{news_dir}/{asof}/{symbol}.jsonl")
    
    if not p.exists():
        logger.info(f"No news file found: {p}")
        return []
    
    try:
        items = []
        with p.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        
        logger.info(f"Loaded {len(items)} news items for {symbol} on {asof}")
        return items
        
    except Exception as e:
        logger.error(f"Error loading news from {p}: {e}")
        return []

def get_recent_news(symbol: str, days_back=3, news_dir="news/parsed"):
    """Load news from multiple recent days."""
    from datetime import datetime, timedelta
    
    all_items = []
    base_date = datetime.now().date()
    
    for i in range(days_back):
        date = base_date - timedelta(days=i)
        asof = date.strftime("%Y-%m-%d")
        items = load_news(symbol, asof, news_dir)
        all_items.extend(items)
    
    return sorted(all_items, key=lambda x: x.get('ts', ''), reverse=True)