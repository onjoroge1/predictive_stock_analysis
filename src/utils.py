import os
import json
import yaml
import logging
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any, Optional
import pytz

def setup_logging(level=logging.INFO):
    """Setup logging configuration."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('app.log', mode='a')
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def save_json(data: Dict[str, Any], filepath: str):
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def load_json(filepath: str) -> Optional[Dict[str, Any]]:
    """Load data from JSON file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

def ensure_dirs():
    """Ensure all necessary directories exist."""
    dirs = [
        "data/raw", "data/proc", "models/checkpoints", 
        "models/scalers", "artifacts"
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)

def align_timezone(df: pd.DataFrame, tz: str = "America/New_York") -> pd.DataFrame:
    """Align dataframe timezone to specified timezone."""
    target_tz = pytz.timezone(tz)
    
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    
    df.index = df.index.tz_convert(target_tz)
    return df

def get_market_hours_mask(df: pd.DataFrame, tz: str = "America/New_York") -> pd.Series:
    """Get mask for market hours (9:30 AM - 4:00 PM ET)."""
    df = align_timezone(df, tz)
    time = df.index.time
    return (time >= pd.Timestamp('09:30:00').time()) & (time <= pd.Timestamp('16:00:00').time())

def forward_fill_missing(df: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Forward fill missing timestamps within market hours."""
    # Create complete time range
    full_range = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=freq,
        tz=df.index.tz
    )
    
    # Reindex and forward fill
    df_complete = df.reindex(full_range)
    market_mask = get_market_hours_mask(df_complete)
    
    # Only forward fill during market hours
    df_complete.loc[market_mask] = df_complete.loc[market_mask].fillna(method='ffill')
    
    return df_complete.dropna()
