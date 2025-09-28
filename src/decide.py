#!/usr/bin/env python3
"""
Decision engine for StockPredictor.
Generates trading decisions based on model predictions.
"""

import sys
import os
import argparse
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from prediction_service import RealTimePredictionService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TradingPolicy:
    """Trading policy implementation."""
    
    def __init__(self, config: Dict):
        self.config = config.get('policy', {})
        self.confidence_min = self.config.get('confidence_min', 0.35)
        self.confidence_min_low_vol = self.config.get('confidence_min_low_vol', 0.30)
        self.prob_up_buy = self.config.get('prob_up_buy', 0.62)
        self.prob_up_sell = self.config.get('prob_up_sell', 0.38)
        self.prob_up_buy_low_vol = self.config.get('prob_up_buy_low_vol', 0.58)
        self.max_position_size = self.config.get('max_position_size', 0.10)
        self.max_daily_risk = self.config.get('max_daily_risk', 0.05)
        self.max_data_freshness_days = self.config.get('max_data_freshness_days', 1)
        self.max_band_width_atr = self.config.get('max_band_width_atr', 1.8)
    
    def evaluate_decision(self, prediction_data: Dict, symbol: str) -> Dict:
        """Evaluate trading decision based on prediction data."""
        
        if not prediction_data or 'predictions' not in prediction_data:
            return {
                'decision': 'PASS',
                'reason': 'no_predictions',
                'confidence': 0.0,
                'size': 0.0
            }
        
        # Get the best horizon (h10 for now)
        horizon = 'h10'
        if horizon not in prediction_data['predictions']:
            horizon = list(prediction_data['predictions'].keys())[0]
        
        pred = prediction_data['predictions'][horizon]
        regime = prediction_data.get('regime', {})
        
        # Extract key metrics
        prob_up = pred.get('probability_up', 0.5)
        confidence = pred.get('confidence', 0.0)
        band_width_norm = pred.get('band_width_norm', 0.0)
        expected_return = pred.get('expected_return', 0.0)
        
        # Data freshness check
        data_freshness = prediction_data.get('data_freshness', {})
        if isinstance(data_freshness, dict):
            days_old = data_freshness.get('days_old', 0)
        else:
            days_old = 0
        if days_old > self.max_data_freshness_days:
        return {
                'decision': 'PASS',
                'reason': 'data_stale',
                'confidence': 0.0,
                'size': 0.0,
                'data_freshness_days': days_old
            }
        
        # Uncertainty check
        if band_width_norm > self.max_band_width_atr:
            return {
                'decision': 'PASS',
                'reason': 'high_uncertainty',
                'confidence': confidence,
                'size': 0.0,
                'band_width_norm': band_width_norm
            }
        
        # Determine confidence threshold based on regime
        if isinstance(regime, dict) and regime is not None:
            vol_regime = regime.get('vol', 'med')
        else:
            vol_regime = 'med'  # Default fallback
        confidence_threshold = self.confidence_min_low_vol if vol_regime == 'low' else self.confidence_min
        
        # Trading decision logic
        if prob_up >= self.prob_up_buy and confidence >= confidence_threshold:
            # Kelly-lite sizing
            size = min((prob_up - 0.5) * 2 * self.max_position_size, self.max_position_size)
        return {
                'decision': 'BUY',
                'reason': 'strong_signal',
                'confidence': confidence,
                'size': size,
                'expected_return': expected_return,
                'probability_up': prob_up
            }
        elif prob_up <= self.prob_up_sell and confidence >= confidence_threshold:
            size = min((0.5 - prob_up) * 2 * self.max_position_size, self.max_position_size)
        return {
                'decision': 'SELL',
                'reason': 'strong_signal',
                'confidence': confidence,
                'size': size,
                'expected_return': expected_return,
                'probability_up': prob_up
            }
        else:
        return {
                'decision': 'PASS',
                'reason': 'insufficient_signal',
                'confidence': confidence,
                'size': 0.0,
                'probability_up': prob_up
            }

def load_config(config_path: str = 'config/production.yaml') -> Dict:
    """Load configuration from file."""
    import yaml
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return {}

def generate_decision_bundle(symbol: str, prediction_data: Dict, decision: Dict, config: Dict) -> Dict:
    """Generate comprehensive decision bundle."""
    
    return {
        'schema': 'decision_bundle.v1',
        'symbol': symbol,
        'timestamp': datetime.now().isoformat(),
        'model_version': config.get('env_fingerprint', {}).get('model_version', '1.0.0'),
        'feature_set_id': config.get('env_fingerprint', {}).get('feature_set_id', 'v3.0-std28'),
        'decision': decision,
        'predictions': prediction_data.get('predictions', {}),
        'regime': prediction_data.get('regime', {}),
        'data_freshness': prediction_data.get('data_freshness', {}),
        'current_price': prediction_data.get('current_price', 0.0),
        'policy_reason': decision.get('reason', 'unknown'),
        'confidence_meta': {
            'precision': decision.get('confidence', 0.0),
            'uncertainty_mult': prediction_data.get('predictions', {}).get('h10', {}).get('band_width_norm', 0.0),
            'perf_mult': 1.0,
            'tags': ['production']
        }
    }

def main():
    """Main decision engine."""
    parser = argparse.ArgumentParser(description='StockPredictor Decision Engine')
    parser.add_argument('--symbols', required=True, help='Comma-separated list of symbols')
    parser.add_argument('--config', default='config/production.yaml', help='Config file path')
    parser.add_argument('--dryrun', action='store_true', help='Dry run mode (no actual trades)')
    parser.add_argument('--validate', action='store_true', help='Validate decisions')
    parser.add_argument('--snapshot', action='store_true', help='Save decision snapshot')
    parser.add_argument('--fresh-data', action='store_true', default=False, help='Use fresh data')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    if not config:
        logger.error("Failed to load configuration")
        sys.exit(1)
    
    # Initialize services
    svc = RealTimePredictionService()
    policy = TradingPolicy(config)
    
    symbols = [s.strip() for s in args.symbols.split(',')]
    decisions = {}
    
    logger.info(f"Processing {len(symbols)} symbols...")
        
        for symbol in symbols:
        try:
            # Get predictions
            prediction_data = svc.get_live_predictions(symbol, fresh_data=args.fresh_data)
            
            if not prediction_data:
                logger.warning(f"No prediction data for {symbol}")
                decisions[symbol] = {
                    'decision': 'PASS',
                    'reason': 'no_data',
                    'confidence': 0.0,
                    'size': 0.0
                }
                continue
            
            # Evaluate decision
            decision = policy.evaluate_decision(prediction_data, symbol)
            
            # Generate decision bundle
            bundle = generate_decision_bundle(symbol, prediction_data, decision, config)
            decisions[symbol] = bundle
            
            # Log decision
            logger.info(f"{symbol}: {decision['decision']} (conf={decision['confidence']:.3f}, size={decision['size']:.3f})")
            
        except Exception as e:
            logger.error(f"Error processing {symbol}: {e}")
            decisions[symbol] = {
                'decision': 'PASS',
                'reason': 'error',
                'confidence': 0.0,
                'size': 0.0,
                'error': str(e)
            }
    
    # Save snapshot if requested
    if args.snapshot:
        snapshot_path = f"decisions/snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.makedirs(os.path.dirname(snapshot_path), exist_ok=True)
        with open(snapshot_path, 'w') as f:
            json.dump(decisions, f, indent=2)
        logger.info(f"Decision snapshot saved to {snapshot_path}")
    
    # Validation
            if args.validate:
        valid_decisions = sum(1 for d in decisions.values() if d.get('decision') != 'PASS')
        total_decisions = len(decisions)
        logger.info(f"Validation: {valid_decisions}/{total_decisions} active decisions")
        
        if valid_decisions == 0:
            logger.warning("No active trading decisions generated")
    
    # Dry run mode
    if args.dryrun:
        logger.info("DRY RUN MODE - No actual trades executed")
        for symbol, decision in decisions.items():
            if decision.get('decision') != 'PASS':
                logger.info(f"Would {decision['decision']} {symbol} (size={decision.get('size', 0):.3f})")
    
    logger.info("Decision engine completed successfully")
    return decisions

if __name__ == "__main__":
    main()