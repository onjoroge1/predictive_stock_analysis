#!/usr/bin/env python3
"""
Quick training script for all 5 symbols to get dashboard working.
"""

import os
import sys
import logging
from datetime import datetime

# Add src to path
sys.path.append('src')

from train_models import train_models, load_config

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """Train models for all symbols quickly."""
    
    logger.info("Starting quick training for all symbols...")
    
    # Load config
    config = load_config()
    symbols = config['data']['symbols']
    
    # Create directories
    os.makedirs('models/checkpoints', exist_ok=True)
    os.makedirs('artifacts', exist_ok=True)
    
    results = {}
    
    for symbol in symbols:
        logger.info(f"=== Training models for {symbol} ===")
        
        try:
            tcn_model, lgbm_model = train_models(symbol, config)
            
            if lgbm_model and len(lgbm_model.models) > 0:
                results[symbol] = {
                    'status': 'success',
                    'lgbm_models': len(lgbm_model.models),
                    'timestamp': datetime.now().isoformat()
                }
                logger.info(f"✅ Successfully trained models for {symbol}")
            else:
                results[symbol] = {
                    'status': 'partial',
                    'error': 'No LightGBM models trained',
                    'timestamp': datetime.now().isoformat()
                }
                logger.warning(f"⚠️  Partial training for {symbol}")
                
        except Exception as e:
            logger.error(f"❌ Failed to train models for {symbol}: {e}")
            results[symbol] = {
                'status': 'failed',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    # Summary
    successful = sum(1 for r in results.values() if r['status'] == 'success')
    total = len(results)
    
    logger.info(f"Training summary: {successful}/{total} symbols completed successfully")
    
    if successful == total:
        logger.info("🎉 All models trained successfully! Dashboard ready.")
    elif successful > 0:
        logger.warning(f"⚠️  Only {successful} symbols trained. Dashboard will show limited data.")
    else:
        logger.error("❌ No models trained successfully. Dashboard may not work properly.")

if __name__ == "__main__":
    main()