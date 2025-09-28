#!/usr/bin/env python3
"""
Data collection script to resolve insufficient prediction history.

This script collects additional historical data for symbols that have
insufficient prediction history for reliable backtesting and metrics.
"""

import os
import sys
import logging
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from data_ingest import sync_symbol, load_cached_data, save_cached_data
    from prediction_service import RealTimePredictionService
except ImportError:
    # Fallback for relative imports
    import importlib.util
    spec = importlib.util.spec_from_file_location("data_ingest", os.path.join(os.path.dirname(__file__), '..', 'src', 'data_ingest.py'))
    data_ingest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_ingest)
    
    spec = importlib.util.spec_from_file_location("prediction_service", os.path.join(os.path.dirname(__file__), '..', 'src', 'prediction_service.py'))
    prediction_service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prediction_service)
    
    sync_symbol = data_ingest.sync_symbol
    load_cached_data = data_ingest.load_cached_data
    save_cached_data = data_ingest.save_cached_data
    RealTimePredictionService = prediction_service.RealTimePredictionService

logger = logging.getLogger(__name__)

class DataCollectionManager:
    """Manages data collection for symbols with insufficient history."""
    
    def __init__(self):
        """Initialize the data collection manager."""
        self.api_key = os.getenv('TWELVE_DATA_API_KEY', 'demo')
        self.min_data_points = 2000  # Minimum for reliable backtesting
        self.target_data_points = 3000  # Target for comprehensive analysis
        
    def check_data_sufficiency(self, symbol: str) -> Dict:
        """
        Check if a symbol has sufficient data for reliable predictions.
        
        Args:
            symbol: Stock symbol to check
            
        Returns:
            Dictionary with data sufficiency information
        """
        logger.info(f"Checking data sufficiency for {symbol}")
        
        try:
            # Load existing data
            df = load_cached_data(symbol, '1day')
            
            if df is None or df.empty:
                return {
                    'symbol': symbol,
                    'has_data': False,
                    'data_points': 0,
                    'sufficient': False,
                    'message': 'No cached data found'
                }
            
            data_points = len(df)
            sufficient = data_points >= self.min_data_points
            
            # Calculate date range
            start_date = df.index.min()
            end_date = df.index.max()
            date_range_days = (end_date - start_date).days
            
            return {
                'symbol': symbol,
                'has_data': True,
                'data_points': data_points,
                'sufficient': sufficient,
                'start_date': str(start_date),
                'end_date': str(end_date),
                'date_range_days': date_range_days,
                'message': f"{data_points} data points ({'sufficient' if sufficient else 'insufficient'})"
            }
            
        except Exception as e:
            return {
                'symbol': symbol,
                'has_data': False,
                'data_points': 0,
                'sufficient': False,
                'message': f"Error checking data: {str(e)}"
            }
    
    def collect_additional_data(self, symbol: str, target_points: int = None) -> Dict:
        """
        Collect additional historical data for a symbol.
        
        Args:
            symbol: Stock symbol to collect data for
            target_points: Target number of data points (default: self.target_data_points)
            
        Returns:
            Dictionary with collection results
        """
        if target_points is None:
            target_points = self.target_data_points
            
        logger.info(f"Collecting additional data for {symbol} (target: {target_points} points)")
        
        try:
            # Check current data
            current_info = self.check_data_sufficiency(symbol)
            
            if not current_info['has_data']:
                # No existing data, collect from scratch
                lookback_days = 3650  # ~10 years
                logger.info(f"No existing data for {symbol}, collecting {lookback_days} days")
            else:
                current_points = current_info['data_points']
                if current_points >= target_points:
                    return {
                        'symbol': symbol,
                        'success': True,
                        'message': f"Already have {current_points} points (target: {target_points})",
                        'data_points': current_points,
                        'new_points': 0
                    }
                
                # Calculate additional days needed
                additional_points = target_points - current_points
                # Estimate ~250 trading days per year
                additional_days = int((additional_points / 250) * 365) + 365  # Add buffer
                lookback_days = 3650 + additional_days  # Start from 10 years + additional
                logger.info(f"Need {additional_points} more points, collecting {lookback_days} days")
            
            # Collect data
            df = sync_symbol(
                symbol=symbol,
                interval='1day',
                lookback_days=lookback_days,
                api_key=self.api_key,
                tz='America/New_York'
            )
            
            if df is None or df.empty:
                return {
                    'symbol': symbol,
                    'success': False,
                    'message': 'No data collected from API',
                    'data_points': 0,
                    'new_points': 0
                }
            
            # Save updated data
            save_cached_data(df, symbol, '1day')
            
            new_points = len(df)
            logger.info(f"Collected {new_points} data points for {symbol}")
            
            return {
                'symbol': symbol,
                'success': True,
                'message': f"Successfully collected {new_points} data points",
                'data_points': new_points,
                'new_points': new_points - current_info.get('data_points', 0)
            }
            
        except Exception as e:
            logger.error(f"Error collecting data for {symbol}: {e}")
            return {
                'symbol': symbol,
                'success': False,
                'message': f"Error: {str(e)}",
                'data_points': 0,
                'new_points': 0
            }
    
    def batch_collect_data(self, symbols: List[str], target_points: int = None) -> Dict:
        """
        Collect additional data for multiple symbols.
        
        Args:
            symbols: List of stock symbols
            target_points: Target number of data points per symbol
            
        Returns:
            Dictionary with batch results
        """
        logger.info(f"Starting batch data collection for {len(symbols)} symbols")
        
        results = {
            'timestamp': datetime.now().isoformat(),
            'total_symbols': len(symbols),
            'successful': 0,
            'failed': 0,
            'symbols': {}
        }
        
        for symbol in symbols:
            logger.info(f"Processing {symbol}...")
            result = self.collect_additional_data(symbol, target_points)
            
            results['symbols'][symbol] = result
            
            if result['success']:
                results['successful'] += 1
            else:
                results['failed'] += 1
        
        logger.info(f"Batch collection completed: {results['successful']} successful, {results['failed']} failed")
        return results
    
    def analyze_data_gaps(self, symbol: str) -> Dict:
        """
        Analyze data gaps and quality issues.
        
        Args:
            symbol: Stock symbol to analyze
            
        Returns:
            Dictionary with gap analysis
        """
        logger.info(f"Analyzing data gaps for {symbol}")
        
        try:
            df = load_cached_data(symbol, '1day')
            
            if df is None or df.empty:
                return {
                    'symbol': symbol,
                    'has_data': False,
                    'message': 'No data to analyze'
                }
            
            # Check for missing values
            missing_data = df.isnull().sum()
            total_missing = missing_data.sum()
            missing_percentage = (total_missing / (len(df) * len(df.columns))) * 100
            
            # Check for duplicate dates
            duplicate_dates = df.index.duplicated().sum()
            
            # Check for gaps in date sequence
            date_diff = df.index.to_series().diff()
            expected_diff = pd.Timedelta(days=1)
            gaps = (date_diff > expected_diff * 2).sum()  # More than 2 days gap
            
            # Check data quality
            price_columns = ['open', 'high', 'low', 'close']
            quality_issues = []
            
            for col in price_columns:
                if col in df.columns:
                    # Check for negative prices
                    negative_prices = (df[col] <= 0).sum()
                    if negative_prices > 0:
                        quality_issues.append(f"{col}: {negative_prices} negative/zero values")
                    
                    # Check for extreme outliers (prices > 10x median)
                    median_price = df[col].median()
                    outliers = (df[col] > median_price * 10).sum()
                    if outliers > 0:
                        quality_issues.append(f"{col}: {outliers} extreme outliers")
            
            return {
                'symbol': symbol,
                'has_data': True,
                'data_points': len(df),
                'date_range': {
                    'start': str(df.index.min()),
                    'end': str(df.index.max()),
                    'days': (df.index.max() - df.index.min()).days
                },
                'missing_data': {
                    'total_missing': int(total_missing),
                    'percentage': round(missing_percentage, 2),
                    'by_column': missing_data.to_dict()
                },
                'data_quality': {
                    'duplicate_dates': int(duplicate_dates),
                    'date_gaps': int(gaps),
                    'quality_issues': quality_issues
                },
                'message': f"Analyzed {len(df)} data points"
            }
            
        except Exception as e:
            return {
                'symbol': symbol,
                'has_data': False,
                'message': f"Error analyzing data: {str(e)}"
            }
    
    def get_symbols_needing_data(self) -> List[str]:
        """
        Get list of symbols that need additional data collection.
        
        Returns:
            List of symbols needing more data
        """
        logger.info("Identifying symbols needing additional data")
        
        # Get symbols from prediction service
        try:
            service = RealTimePredictionService()
            all_symbols = service.config.get('data', {}).get('symbols', [])
        except:
            # Fallback to config file
            import yaml
            with open('config/settings.yaml', 'r') as f:
                config = yaml.safe_load(f)
            all_symbols = config.get('data', {}).get('symbols', [])
        
        symbols_needing_data = []
        
        for symbol in all_symbols:
            info = self.check_data_sufficiency(symbol)
            if not info['sufficient']:
                symbols_needing_data.append(symbol)
                logger.info(f"{symbol}: {info['message']}")
        
        return symbols_needing_data


def main():
    """Command-line interface for data collection."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Collect additional historical data')
    parser.add_argument('symbols', nargs='*', help='Stock symbols to collect data for (default: all symbols needing data)')
    parser.add_argument('--target-points', type=int, default=3000, help='Target number of data points per symbol')
    parser.add_argument('--analyze', action='store_true', help='Analyze data gaps instead of collecting')
    parser.add_argument('--check-only', action='store_true', help='Only check data sufficiency, do not collect')
    
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Initialize manager
    manager = DataCollectionManager()
    
    # Determine symbols to process
    if args.symbols:
        symbols = args.symbols
    else:
        symbols = manager.get_symbols_needing_data()
        if not symbols:
            print("All symbols have sufficient data!")
            return
    
    print(f"Processing {len(symbols)} symbols: {', '.join(symbols)}")
    
    if args.analyze:
        # Analyze data gaps
        print("\n=== Data Gap Analysis ===")
        for symbol in symbols:
            result = manager.analyze_data_gaps(symbol)
            print(f"\n{symbol}:")
            print(f"  Data Points: {result.get('data_points', 0)}")
            print(f"  Date Range: {result.get('date_range', {}).get('start', 'N/A')} to {result.get('date_range', {}).get('end', 'N/A')}")
            print(f"  Missing Data: {result.get('missing_data', {}).get('percentage', 0)}%")
            print(f"  Quality Issues: {len(result.get('data_quality', {}).get('quality_issues', []))}")
    
    elif args.check_only:
        # Check data sufficiency only
        print("\n=== Data Sufficiency Check ===")
        for symbol in symbols:
            result = manager.check_data_sufficiency(symbol)
            print(f"{symbol}: {result['message']}")
    
    else:
        # Collect additional data
        if len(symbols) == 1:
            result = manager.collect_additional_data(symbols[0], args.target_points)
            print(f"\n=== Data Collection Result for {symbols[0]} ===")
            print(f"Success: {result['success']}")
            print(f"Message: {result['message']}")
            print(f"Data Points: {result['data_points']}")
            print(f"New Points: {result['new_points']}")
        else:
            results = manager.batch_collect_data(symbols, args.target_points)
            print(f"\n=== Batch Data Collection Results ===")
            print(f"Total: {results['total_symbols']}")
            print(f"Successful: {results['successful']}")
            print(f"Failed: {results['failed']}")
            
            for symbol, result in results['symbols'].items():
                print(f"\n{symbol}: {'SUCCESS' if result['success'] else 'FAILED'}")
                print(f"  Message: {result['message']}")
                print(f"  Data Points: {result['data_points']}")


if __name__ == '__main__':
    main()
