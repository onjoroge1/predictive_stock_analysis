import os
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
from typing import Optional, List
import logging
try:
    from .utils import ensure_dirs, align_timezone, forward_fill_missing
except ImportError:
    from utils import ensure_dirs, align_timezone, forward_fill_missing

logger = logging.getLogger(__name__)

class TwelveDataClient:
    """Client for Twelve Data API with rate limiting and caching."""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.twelvedata.com"
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 10 requests per second max
        
    def _rate_limit(self):
        """Ensure rate limiting compliance."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.time()
    
    def fetch_ohlcv(self, symbol: str, interval: str, start_date: str, 
                   end_date: Optional[str] = None, outputsize: int = 5000) -> pd.DataFrame:
        """Fetch OHLCV data from Twelve Data API."""
        self._rate_limit()
        
        params = {
            'symbol': symbol,
            'interval': interval,
            'apikey': self.api_key,
            'format': 'JSON',
            'outputsize': outputsize,
            'start_date': start_date
        }
        
        if end_date:
            if hasattr(end_date, 'strftime'):
                params['end_date'] = end_date.strftime('%Y-%m-%d')
            else:
                params['end_date'] = end_date
            
        try:
            response = requests.get(f"{self.base_url}/time_series", params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'values' not in data:
                logger.error(f"No data returned for {symbol}: {data}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(data['values'])
            
            # Clean and convert data types
            df['datetime'] = pd.to_datetime(df['datetime'])
            df = df.set_index('datetime')
            
            # Convert price columns to float
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
            
            # Sort by datetime
            df = df.sort_index()
            
            logger.info(f"Fetched {len(df)} rows for {symbol}")
            return df
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed for {symbol}: {e}")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error processing data for {symbol}: {e}")
            return pd.DataFrame()

def get_cache_path(symbol: str, interval: str) -> str:
    """Get cache file path for symbol and interval."""
    # Construct absolute path relative to workspace root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    workspace_root = os.path.dirname(script_dir)
    return os.path.join(workspace_root, "data", "raw", f"{symbol}_{interval}.parquet")

def load_cached_data(symbol: str, interval: str) -> Optional[pd.DataFrame]:
    """Load cached data if available."""
    cache_path = get_cache_path(symbol, interval)
    
    if os.path.exists(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            logger.info(f"Loaded cached data for {symbol}: {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading cached data: {e}")
    
    return None

def save_cached_data(df: pd.DataFrame, symbol: str, interval: str):
    """Save data to cache."""
    ensure_dirs()
    cache_path = get_cache_path(symbol, interval)
    
    try:
        df.to_parquet(cache_path)
        logger.info(f"Cached data for {symbol}: {len(df)} rows")
    except Exception as e:
        logger.error(f"Error caching data: {e}")

def sync_symbol(symbol: str, interval: str, lookback_days: int, 
               api_key: str, tz: str = "America/New_York") -> pd.DataFrame:
    """Sync data for a symbol with caching and incremental updates."""
    
    # Load existing cached data
    cached_df = load_cached_data(symbol, interval)
    
    # Calculate date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=lookback_days)
    
    if cached_df is not None and not cached_df.empty:
        # Get only new data since last cached timestamp
        last_cached = cached_df.index.max()
        if hasattr(last_cached, 'tz') and last_cached.tz is None:
            last_cached = last_cached.tz_localize('UTC')
        elif not hasattr(last_cached, 'tz'):
            last_cached = pd.Timestamp(last_cached).tz_localize('UTC')
        
        # Start from day after last cached data
        if hasattr(last_cached, 'tz_convert'):
            start_date = max(start_date, last_cached.tz_convert('UTC').replace(tzinfo=None) + timedelta(days=1))
        else:
            start_date = max(start_date, last_cached.replace(tzinfo=None) + timedelta(days=1))
    
    # Don't fetch if start_date is in the future
    if start_date >= end_date:
        logger.info(f"No new data needed for {symbol}")
        return align_timezone(cached_df, tz) if cached_df is not None else pd.DataFrame()
    
    # Fetch new data
    client = TwelveDataClient(api_key)
    new_df = client.fetch_ohlcv(
        symbol=symbol,
        interval=interval,
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d')
    )
    
    if new_df.empty:
        logger.warning(f"No new data fetched for {symbol}")
        return align_timezone(cached_df, tz) if cached_df is not None else pd.DataFrame()
    
    # Combine with cached data
    if cached_df is not None and not cached_df.empty:
        # Ensure both dataframes have consistent timezone before concat
        cached_df = align_timezone(cached_df, tz)
        new_df = align_timezone(new_df, tz)
        
        # Remove any overlap
        new_df = new_df[~new_df.index.isin(cached_df.index)]
        df = pd.concat([cached_df, new_df]).sort_index()
    else:
        df = new_df
        # Align timezone for single dataframe
        df = align_timezone(df, tz)
    
    # Remove duplicates and clean
    df = df[~df.index.duplicated(keep='last')]
    df = df.dropna(subset=['open', 'high', 'low', 'close'])
    
    # Forward fill missing timestamps during market hours
    # Convert interval to pandas frequency
    if interval == '1day':
        freq = '1D'
    elif 'min' in interval:
        freq = interval.replace('min', 'T')
    else:
        freq = interval
    
    df = forward_fill_missing(df, freq=freq)
    
    # Cache the updated data
    save_cached_data(df, symbol, interval)
    
    logger.info(f"Synced {symbol}: {len(df)} total rows")
    return df

def sync_all_symbols(symbols: List[str], interval: str, lookback_days: int, 
                    api_key: str, tz: str = "America/New_York") -> dict:
    """Sync data for all symbols."""
    results = {}
    
    for symbol in symbols:
        try:
            df = sync_symbol(symbol, interval, lookback_days, api_key, tz)
            results[symbol] = df
            logger.info(f"Successfully synced {symbol}")
        except Exception as e:
            logger.error(f"Failed to sync {symbol}: {e}")
            results[symbol] = pd.DataFrame()
    
    return results
