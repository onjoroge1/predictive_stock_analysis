#!/usr/bin/env python3
"""
Quick-start collector for new stock symbols.

This module provides automated symbol onboarding with validation,
data collection, model training, and health checks.
"""

import os
import sys
import logging
import yaml
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_ingest import sync_symbol, load_cached_data, save_cached_data
from features import FeatureEngine
from train_per_symbol import train_symbol_models
from prediction_service import RealTimePredictionService

logger = logging.getLogger(__name__)

class SymbolOnboardingPipeline:
    """Automated pipeline for adding new stock symbols to the system."""
    
    def __init__(self, config_path: str = None):
        """Initialize the onboarding pipeline."""
        if config_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workspace_root = os.path.dirname(script_dir)
            config_path = os.path.join(workspace_root, "config", "settings.yaml")
        
        self.config_path = config_path
        self.config = self._load_config()
        from env_config import get_api_key
        self.api_key = get_api_key('TWELVE_DATA_API_KEY')
        
        # Minimum requirements
        self.min_data_points = 200  # Minimum bars needed for training
        self.min_history_days = 750  # Minimum history for reliable training
        self.required_features = 27  # Expected number of features
        
    def _load_config(self) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}
    
    def validate_symbol(self, symbol: str) -> Tuple[bool, str]:
        """
        Validate if a symbol can be added to the system.
        
        Args:
            symbol: Stock symbol to validate
            
        Returns:
            Tuple of (is_valid, reason)
        """
        logger.info(f"Validating symbol: {symbol}")
        
        # Check if symbol already exists
        existing_symbols = self.config.get('data', {}).get('symbols', [])
        if symbol in existing_symbols:
            return False, f"Symbol {symbol} already exists in configuration"
        
        # Check API key
        if self.api_key == 'demo':
            logger.warning("Using demo API key - limited functionality")
        else:
            logger.info(f"Using API key: {self.api_key[:8]}...")
        
        # Test data availability
        try:
            # Try to fetch a small amount of data to test availability
            test_df = sync_symbol(
                symbol=symbol,
                interval=self.config['data']['interval'],
                lookback_days=30,  # Just 30 days for validation
                api_key=self.api_key
            )
            
            if test_df is None or test_df.empty:
                return False, f"No data available for symbol {symbol}"
            
            if len(test_df) < 10:
                return False, f"Insufficient data for {symbol}: only {len(test_df)} bars"
            
            # Check data quality
            required_columns = ['open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in test_df.columns]
            if missing_columns:
                return False, f"Missing required columns: {missing_columns}"
            
            # Check for sufficient price data
            if test_df['close'].isna().sum() > len(test_df) * 0.1:  # More than 10% missing
                return False, f"Too many missing price data points for {symbol}"
            
            return True, f"Symbol {symbol} validated successfully"
            
        except Exception as e:
            return False, f"Error validating {symbol}: {str(e)}"
    
    def collect_initial_data(self, symbol: str) -> Tuple[bool, str, Optional[pd.DataFrame]]:
        """
        Collect initial historical data for a new symbol.
        
        Args:
            symbol: Stock symbol to collect data for
            
        Returns:
            Tuple of (success, message, dataframe)
        """
        logger.info(f"Collecting initial data for {symbol}")
        
        try:
            # Collect maximum available history
            df = sync_symbol(
                symbol=symbol,
                interval=self.config['data']['interval'],
                lookback_days=self.config['data']['history_days'],  # Use full history
                api_key=self.api_key,
                tz=self.config['data']['tz']
            )
            
            if df is None or df.empty:
                return False, f"No data collected for {symbol}", None
            
            if len(df) < self.min_data_points:
                return False, f"Insufficient data for {symbol}: {len(df)} < {self.min_data_points}", None
            
            # Save to cache
            save_cached_data(df, symbol, self.config['data']['interval'])
            
            logger.info(f"Collected {len(df)} bars for {symbol}")
            return True, f"Successfully collected {len(df)} bars for {symbol}", df
            
        except Exception as e:
            return False, f"Error collecting data for {symbol}: {str(e)}", None
    
    def train_models(self, symbol: str) -> Tuple[bool, str]:
        """
        Train models for a new symbol.
        
        Args:
            symbol: Stock symbol to train models for
            
        Returns:
            Tuple of (success, message)
        """
        logger.info(f"Training models for {symbol}")
        
        try:
            # Use the existing training function
            success = train_symbol_models(symbol, self.config)
            
            if success:
                return True, f"Successfully trained models for {symbol}"
            else:
                return False, f"Model training failed for {symbol}"
                
        except Exception as e:
            return False, f"Error training models for {symbol}: {str(e)}"
    
    def update_configuration(self, symbol: str, sector_etf: str = None) -> Tuple[bool, str]:
        """
        Update configuration to include the new symbol.
        
        Args:
            symbol: Stock symbol to add
            sector_etf: Optional sector ETF for sector beta calculation
            
        Returns:
            Tuple of (success, message)
        """
        logger.info(f"Updating configuration for {symbol}")
        
        try:
            # Add symbol to symbols list
            if 'data' not in self.config:
                self.config['data'] = {}
            if 'symbols' not in self.config['data']:
                self.config['data']['symbols'] = []
            
            if symbol not in self.config['data']['symbols']:
                self.config['data']['symbols'].append(symbol)
            
            # Add sector ETF mapping if provided
            if sector_etf:
                if 'sector_etfs' not in self.config:
                    self.config['sector_etfs'] = {}
                self.config['sector_etfs'][symbol] = sector_etf
            
            # Write updated config
            with open(self.config_path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
            
            return True, f"Successfully updated configuration for {symbol}"
            
        except Exception as e:
            return False, f"Error updating configuration for {symbol}: {str(e)}"
    
    def health_check(self, symbol: str) -> Tuple[bool, str, Dict]:
        """
        Perform health check on the newly added symbol.
        
        Args:
            symbol: Stock symbol to check
            
        Returns:
            Tuple of (is_healthy, message, health_data)
        """
        logger.info(f"Performing health check for {symbol}")
        
        health_data = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'checks': {}
        }
        
        try:
            # Check 1: Data availability
            df = load_cached_data(symbol, self.config['data']['interval'])
            if df is None or df.empty:
                health_data['checks']['data'] = {'status': 'FAIL', 'message': 'No cached data found'}
                return False, f"No data available for {symbol}", health_data
            else:
                health_data['checks']['data'] = {
                    'status': 'PASS', 
                    'message': f"{len(df)} bars available",
                    'latest_date': str(df.index.max())
                }
            
            # Check 2: Model files
            model_dir = Path("models/checkpoints")
            required_files = [
                f"lgbm_model_{symbol}_h5.pkl",
                f"lgbm_model_{symbol}_h10.pkl", 
                f"lgbm_model_{symbol}_h20.pkl",
                f"feature_scaler_{symbol}.pkl"
            ]
            
            missing_models = []
            for file in required_files:
                if not (model_dir / file).exists():
                    missing_models.append(file)
            
            if missing_models:
                health_data['checks']['models'] = {
                    'status': 'FAIL',
                    'message': f"Missing model files: {missing_models}"
                }
                return False, f"Missing model files for {symbol}", health_data
            else:
                health_data['checks']['models'] = {
                    'status': 'PASS',
                    'message': "All model files present"
                }
            
            # Check 3: Feature generation
            try:
                feature_engine = FeatureEngine(self.config['features'])
                features_df = feature_engine.build_features(df)
                
                if features_df.empty:
                    health_data['checks']['features'] = {
                        'status': 'FAIL',
                        'message': 'No features generated'
                    }
                    return False, f"Feature generation failed for {symbol}", health_data
                else:
                    health_data['checks']['features'] = {
                        'status': 'PASS',
                        'message': f"{features_df.shape[1]} features generated",
                        'feature_count': features_df.shape[1]
                    }
            except Exception as e:
                health_data['checks']['features'] = {
                    'status': 'FAIL',
                    'message': f"Feature generation error: {str(e)}"
                }
                return False, f"Feature generation failed for {symbol}: {str(e)}", health_data
            
            # Check 4: Prediction service integration
            try:
                service = RealTimePredictionService()
                if symbol in service.models:
                    health_data['checks']['prediction_service'] = {
                        'status': 'PASS',
                        'message': "Successfully loaded in prediction service"
                    }
                else:
                    health_data['checks']['prediction_service'] = {
                        'status': 'WARN',
                        'message': "Not loaded in prediction service (may need restart)"
                    }
            except Exception as e:
                health_data['checks']['prediction_service'] = {
                    'status': 'WARN',
                    'message': f"Prediction service check failed: {str(e)}"
                }
            
            return True, f"Health check passed for {symbol}", health_data
            
        except Exception as e:
            health_data['checks']['general'] = {
                'status': 'FAIL',
                'message': f"Health check error: {str(e)}"
            }
            return False, f"Health check failed for {symbol}: {str(e)}", health_data
    
    def onboard_symbol(self, symbol: str, sector_etf: str = None, 
                      skip_validation: bool = False) -> Dict:
        """
        Complete onboarding pipeline for a new symbol.
        
        Args:
            symbol: Stock symbol to onboard
            sector_etf: Optional sector ETF for sector beta calculation
            skip_validation: Skip initial validation (use with caution)
            
        Returns:
            Dictionary with onboarding results
        """
        logger.info(f"Starting onboarding pipeline for {symbol}")
        
        results = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat(),
            'steps': {},
            'success': False,
            'message': ''
        }
        
        try:
            # Step 1: Validation
            if not skip_validation:
                is_valid, reason = self.validate_symbol(symbol)
                results['steps']['validation'] = {
                    'success': is_valid,
                    'message': reason
                }
                
                if not is_valid:
                    results['message'] = f"Validation failed: {reason}"
                    return results
            else:
                results['steps']['validation'] = {
                    'success': True,
                    'message': 'Validation skipped'
                }
            
            # Step 2: Data Collection
            success, message, df = self.collect_initial_data(symbol)
            results['steps']['data_collection'] = {
                'success': success,
                'message': message,
                'data_points': len(df) if df is not None else 0
            }
            
            if not success:
                results['message'] = f"Data collection failed: {message}"
                return results
            
            # Step 3: Model Training
            success, message = self.train_models(symbol)
            results['steps']['model_training'] = {
                'success': success,
                'message': message
            }
            
            if not success:
                results['message'] = f"Model training failed: {message}"
                return results
            
            # Step 4: Configuration Update
            success, message = self.update_configuration(symbol, sector_etf)
            results['steps']['configuration'] = {
                'success': success,
                'message': message
            }
            
            if not success:
                results['message'] = f"Configuration update failed: {message}"
                return results
            
            # Step 5: Health Check
            is_healthy, message, health_data = self.health_check(symbol)
            results['steps']['health_check'] = {
                'success': is_healthy,
                'message': message,
                'data': health_data
            }
            
            if is_healthy:
                results['success'] = True
                results['message'] = f"Successfully onboarded {symbol}"
            else:
                results['message'] = f"Onboarding completed but health check failed: {message}"
            
            return results
            
        except Exception as e:
            results['message'] = f"Onboarding pipeline failed: {str(e)}"
            logger.error(f"Onboarding pipeline error for {symbol}: {e}")
            return results
    
    def batch_onboard(self, symbols: List[str], sector_mapping: Dict[str, str] = None) -> Dict:
        """
        Onboard multiple symbols in batch.
        
        Args:
            symbols: List of stock symbols to onboard
            sector_mapping: Optional mapping of symbol to sector ETF
            
        Returns:
            Dictionary with batch results
        """
        logger.info(f"Starting batch onboarding for {len(symbols)} symbols")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'total_symbols': len(symbols),
            'successful': 0,
            'failed': 0,
            'symbols': {}
        }
        
        for symbol in symbols:
            sector_etf = sector_mapping.get(symbol) if sector_mapping else None
            symbol_result = self.onboard_symbol(symbol, sector_etf)
            
            results['symbols'][symbol] = symbol_result
            
            if symbol_result['success']:
                results['successful'] += 1
            else:
                results['failed'] += 1
        
        logger.info(f"Batch onboarding completed: {results['successful']} successful, {results['failed']} failed")
        return results


def main():
    """Command-line interface for symbol onboarding."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Onboard new stock symbols')
    parser.add_argument('symbols', nargs='+', help='Stock symbols to onboard')
    parser.add_argument('--sector-etf', help='Sector ETF for sector beta calculation')
    parser.add_argument('--skip-validation', action='store_true', help='Skip initial validation')
    parser.add_argument('--config', help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Initialize pipeline
    pipeline = SymbolOnboardingPipeline(args.config)
    
    # Onboard symbols
    if len(args.symbols) == 1:
        # Single symbol
        result = pipeline.onboard_symbol(
            args.symbols[0], 
            args.sector_etf, 
            args.skip_validation
        )
        
        print(f"\n=== Onboarding Result for {args.symbols[0]} ===")
        print(f"Success: {result['success']}")
        print(f"Message: {result['message']}")
        
        for step, data in result['steps'].items():
            print(f"\n{step.upper()}:")
            print(f"  Success: {data['success']}")
            print(f"  Message: {data['message']}")
    else:
        # Multiple symbols
        sector_mapping = {args.symbols[0]: args.sector_etf} if args.sector_etf else None
        results = pipeline.batch_onboard(args.symbols, sector_mapping)
        
        print(f"\n=== Batch Onboarding Results ===")
        print(f"Total: {results['total_symbols']}")
        print(f"Successful: {results['successful']}")
        print(f"Failed: {results['failed']}")
        
        for symbol, result in results['symbols'].items():
            print(f"\n{symbol}: {'SUCCESS' if result['success'] else 'FAILED'}")
            print(f"  Message: {result['message']}")


if __name__ == '__main__':
    main()
