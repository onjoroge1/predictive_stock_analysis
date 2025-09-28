#!/usr/bin/env python3
"""
Automated symbol onboarding script.
Detects new symbols, collects data, trains models, and validates.
"""

import os
import sys
import yaml
from pathlib import Path
import logging

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collect_prices_av import detect_new_symbols, backfill_two_years
from train_simplified import main as train_main

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_config():
    """Load configuration."""
    try:
        with open('config/settings.yaml', 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return None

def onboard_new_symbols():
    """Detect and onboard new symbols."""
    logger.info("🔍 Checking for new symbols to onboard")
    
    # Load config
    cfg = load_config()
    if cfg is None:
        return False
    
    # Get symbols and data directory
    syms = [s.upper() for s in cfg["data"]["symbols"]]
    raw = Path(cfg["paths"]["data_raw"])
    years = int(cfg["data"].get("years", 2))
    
    # Detect new symbols
    new_syms = detect_new_symbols(syms, raw)
    
    if not new_syms:
        logger.info("No new symbols to onboard")
        return True
    
    logger.info(f"Found new symbols: {new_syms}")
    
    try:
        # Collect data for new symbols
        logger.info("📊 Collecting data for new symbols...")
        backfill_two_years(new_syms, raw, years=years, per_min=5)
        
        # Train models for new symbols
        logger.info("🤖 Training models for new symbols...")
        sys.argv = ["", "--symbols", ",".join(new_syms)]
        train_main()
        
        logger.info(f"✅ Successfully onboarded: {new_syms}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error onboarding symbols: {e}")
        return False

def main():
    """Main function."""
    logger.info("🚀 Starting automated symbol onboarding")
    
    success = onboard_new_symbols()
    
    if success:
        logger.info("✅ Onboarding completed successfully")
    else:
        logger.error("❌ Onboarding failed")
        sys.exit(1)

if __name__ == '__main__':
    main()
