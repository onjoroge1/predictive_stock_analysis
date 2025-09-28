#!/usr/bin/env python3
"""
Retrain a symbol with enhanced regression models and residual-based conformal prediction.
"""

import sys
import os
import argparse
import logging

# Add src to path
sys.path.insert(0, 'src')

from train_per_symbol_enhanced import train_symbol_models_enhanced, load_config

def main():
    """Retrain enhanced models for a symbol."""
    parser = argparse.ArgumentParser(description='Retrain enhanced models for a symbol')
    parser.add_argument('--symbol', type=str, required=True, help='Symbol to retrain (e.g., AAPL)')
    parser.add_argument('--config', type=str, default='config/settings.yaml', help='Config file path')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    logger.info(f"Starting enhanced retraining for {args.symbol}")
    
    # Load config
    config = load_config()
    
    # Ensure directories exist
    os.makedirs('models/checkpoints', exist_ok=True)
    os.makedirs('models/scalers', exist_ok=True)
    os.makedirs('artifacts', exist_ok=True)
    
    # Train enhanced models
    success = train_symbol_models_enhanced(args.symbol, config)
    
    if success:
        logger.info(f"Enhanced retraining completed successfully for {args.symbol}")
        logger.info("You can now test the enhanced predictions with:")
        logger.info(f"   python -c \"from src.prediction_service import get_prediction_service; svc = get_prediction_service(); result = svc.get_live_predictions('{args.symbol}'); print('Expected Return:', result['predictions']['h10']['expected_return'])\"")
    else:
        logger.error(f"Enhanced retraining failed for {args.symbol}")
        sys.exit(1)

if __name__ == "__main__":
    main()
