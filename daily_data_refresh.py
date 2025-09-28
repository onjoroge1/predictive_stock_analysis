#!/usr/bin/env python3
"""
Daily data refresh automation for StockPredictor.
Runs after market close to collect fresh data and update models.
"""

import os
import sys
import logging
import schedule
import time
from datetime import datetime, timezone
import pandas as pd
from typing import List, Dict
import yaml

# Add src to path
sys.path.insert(0, 'src')

from data_ingest import sync_symbol, load_cached_data
from train_per_symbol_enhanced import train_symbol_models_enhanced
from prediction_service import get_prediction_service
from env_config import get_api_key

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/daily_refresh.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DailyDataRefresh:
    """Handles daily data refresh and model updates."""
    
    def __init__(self, config_path: str = 'config/settings.yaml'):
        """Initialize the daily refresh system."""
        self.config = self.load_config(config_path)
        self.symbols = self.config.get('symbols', ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META', 'UBER'])
        self.api_key = get_api_key('TWELVE_DATA_API_KEY')
        self.interval = self.config['data']['interval']
        
        # Ensure logs directory exists
        os.makedirs('logs', exist_ok=True)
        
    def load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}
    
    def is_market_closed(self) -> bool:
        """Check if US stock market is closed."""
        now = datetime.now(timezone.utc)
        # Convert to EST (UTC-5) or EDT (UTC-4)
        est_hour = (now.hour - 5) % 24  # Simple EST conversion
        
        # Market hours: 9:30 AM - 4:00 PM EST, Monday-Friday
        is_weekday = now.weekday() < 5  # Monday=0, Sunday=6
        is_market_hours = 9.5 <= est_hour + (now.minute / 60) <= 16
        
        return not (is_weekday and is_market_hours)
    
    def collect_fresh_data(self, symbol: str) -> bool:
        """Collect fresh data for a symbol."""
        try:
            logger.info(f"Collecting fresh data for {symbol}")
            
            # Sync fresh data (last 2 days to ensure we have today's data)
            df = sync_symbol(
                symbol, 
                self.interval, 
                lookback_days=2, 
                api_key=self.api_key
            )
            
            if df is None or len(df) < 1:
                logger.warning(f"No fresh data collected for {symbol}")
                return False
            
            # Check if we have data from today
            latest_date = df.index[-1].date()
            today = datetime.now().date()
            
            if latest_date < today:
                logger.warning(f"Latest data for {symbol} is from {latest_date}, not today")
                return False
            
            logger.info(f"Successfully collected fresh data for {symbol}: {len(df)} bars, latest: {latest_date}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to collect fresh data for {symbol}: {e}")
            return False
    
    def retrain_models(self, symbol: str) -> bool:
        """Retrain models for a symbol with fresh data."""
        try:
            logger.info(f"Retraining models for {symbol}")
            
            # Use enhanced training with regression models
            success = train_symbol_models_enhanced(symbol, self.config)
            
            if success:
                logger.info(f"Successfully retrained models for {symbol}")
                return True
            else:
                logger.error(f"Failed to retrain models for {symbol}")
                return False
                
        except Exception as e:
            logger.error(f"Error retraining models for {symbol}: {e}")
            return False
    
    def validate_predictions(self, symbol: str) -> bool:
        """Validate that predictions are working correctly."""
        try:
            logger.info(f"Validating predictions for {symbol}")
            
            svc = get_prediction_service()
            result = svc.get_live_predictions(symbol, fresh_data=False)
            
            if result is None:
                logger.error(f"No predictions generated for {symbol}")
                return False
            
            # Check for flat 50/0/0 symptoms
            predictions = result.get('predictions', {})
            for horizon, pred in predictions.items():
                if isinstance(pred, dict):
                    p_up = pred.get('probability_up', 0.5)
                    exp_ret = pred.get('expected_return', 0.0)
                    confidence = pred.get('confidence', 0.0)
                    
                    if p_up == 0.5 and exp_ret == 0.0 and confidence == 0.0:
                        logger.error(f"Flat 50/0/0 symptoms detected for {symbol} {horizon}")
                        return False
            
            logger.info(f"Predictions validated for {symbol}")
            return True
            
        except Exception as e:
            logger.error(f"Error validating predictions for {symbol}: {e}")
            return False
    
    def run_daily_refresh(self):
        """Run the complete daily refresh process."""
        logger.info("=== Starting Daily Data Refresh ===")
        
        if not self.is_market_closed():
            logger.info("Market is still open, skipping refresh")
            return
        
        results = {
            'data_collection': {},
            'model_training': {},
            'prediction_validation': {}
        }
        
        # Step 1: Collect fresh data for all symbols
        logger.info("Step 1: Collecting fresh data...")
        for symbol in self.symbols:
            results['data_collection'][symbol] = self.collect_fresh_data(symbol)
        
        # Step 2: Retrain models for symbols with fresh data
        logger.info("Step 2: Retraining models...")
        for symbol in self.symbols:
            if results['data_collection'][symbol]:
                results['model_training'][symbol] = self.retrain_models(symbol)
            else:
                logger.warning(f"Skipping model retraining for {symbol} - no fresh data")
                results['model_training'][symbol] = False
        
        # Step 3: Validate predictions
        logger.info("Step 3: Validating predictions...")
        for symbol in self.symbols:
            if results['model_training'][symbol]:
                results['prediction_validation'][symbol] = self.validate_predictions(symbol)
            else:
                results['prediction_validation'][symbol] = False
        
        # Summary
        logger.info("=== Daily Refresh Summary ===")
        for symbol in self.symbols:
            data_ok = results['data_collection'][symbol]
            model_ok = results['model_training'][symbol]
            pred_ok = results['prediction_validation'][symbol]
            
            status = "✅" if all([data_ok, model_ok, pred_ok]) else "❌"
            logger.info(f"{status} {symbol}: Data={data_ok}, Model={model_ok}, Predictions={pred_ok}")
        
        logger.info("=== Daily Refresh Complete ===")
    
    def schedule_daily_refresh(self):
        """Schedule daily refresh at 5:30 PM EST (after market close)."""
        logger.info("Scheduling daily refresh at 5:30 PM EST")
        
        # Schedule for 5:30 PM EST (22:30 UTC)
        schedule.every().day.at("22:30").do(self.run_daily_refresh)
        
        # Also schedule a backup at 6:00 PM EST
        schedule.every().day.at("23:00").do(self.run_daily_refresh)
        
        logger.info("Daily refresh scheduled. Starting scheduler...")
        
        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute

def main():
    """Main function for daily refresh."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Daily data refresh for StockPredictor')
    parser.add_argument('--run-now', action='store_true', help='Run refresh immediately')
    parser.add_argument('--schedule', action='store_true', help='Start scheduled refresh')
    parser.add_argument('--symbol', type=str, help='Refresh specific symbol only')
    
    args = parser.parse_args()
    
    refresh = DailyDataRefresh()
    
    if args.run_now:
        if args.symbol:
            # Refresh specific symbol
            refresh.symbols = [args.symbol]
        refresh.run_daily_refresh()
    elif args.schedule:
        refresh.schedule_daily_refresh()
    else:
        print("Use --run-now to refresh immediately or --schedule to start scheduler")

if __name__ == "__main__":
    main()
