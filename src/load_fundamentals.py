"""
Load fundamental data from Alpha Vantage JSON files.
"""

import json
import pathlib
import logging

logger = logging.getLogger(__name__)

def load_fundamentals(symbol: str, asof: str, news_dir="news/parsed"):
    """Load fundamental data for a symbol and date."""
    p = pathlib.Path(f"{news_dir}/{asof}/{symbol}_fundamentals.json")
    
    if not p.exists():
        logger.info(f"No fundamental file found: {p}")
        return {}
    
    try:
        with p.open('r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"Loaded fundamental data for {symbol} on {asof}")
        return data
        
    except Exception as e:
        logger.error(f"Error loading fundamentals from {p}: {e}")
        return {}

def get_recent_fundamentals(symbol: str, days_back=5, news_dir="news/parsed"):
    """Get most recent fundamental data for a symbol."""
    import datetime as dt
    
    for i in range(days_back):
        date = (dt.date.today() - dt.timedelta(days=i)).isoformat()
        data = load_fundamentals(symbol, date, news_dir)
        if data:
            return data
    
    logger.warning(f"No fundamental data found for {symbol} in last {days_back} days")
    return {}