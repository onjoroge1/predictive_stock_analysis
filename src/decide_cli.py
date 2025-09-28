#!/usr/bin/env python3
"""
Command-line interface for decision engine testing.
"""

import os
import sys
import argparse
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from decide import DecisionEngine

def main():
    """Main function for decision CLI."""
    parser = argparse.ArgumentParser(description='Test decision engine')
    parser.add_argument('--symbols', required=True, help='Comma-separated list of symbols')
    parser.add_argument('--asof', default=datetime.now().strftime('%Y-%m-%d'), help='Date (YYYY-MM-DD)')
    parser.add_argument('--dryrun', action='store_true', help='Dry run mode')
    parser.add_argument('--validate', action='store_true', help='Validate decisions')
    
    args = parser.parse_args()
    
    # Parse symbols
    symbols = [s.strip().upper() for s in args.symbols.split(',')]
    
    print(f"🧠 Testing decision engine for symbols: {symbols}")
    print(f"📅 Date: {args.asof}")
    print(f"🔍 Dry run: {args.dryrun}")
    print(f"✅ Validate: {args.validate}")
    
    # Initialize decision engine
    engine = DecisionEngine()
    
    # Test each symbol
    for symbol in symbols:
        print(f"\n--- Testing {symbol} ---")
        
        try:
            # Get model data (placeholder for now)
            model_data = {
                'predictions': {
                    'h5': {'direction': 'up', 'probability': 0.65},
                    'h10': {'direction': 'up', 'probability': 0.62},
                    'h20': {'direction': 'down', 'probability': 0.58}
                },
                'uncertainty': {
                    'bandw_norm_h5': 0.8,
                    'bandw_norm_h10': 1.2,
                    'bandw_norm_h20': 1.5
                }
            }
            
            # Run decision pipeline
            result = engine.run_for_symbol(symbol, args.asof, model_data)
            
            if result:
                print(f"✅ Decision: {result.get('action', 'NO-TRADE')}")
                print(f"   Confidence: {result.get('confidence', 'N/A')}")
                print(f"   Size: {result.get('size', 0.0)}")
            else:
                print(f"❌ No decision generated")
                
        except Exception as e:
            print(f"❌ Error testing {symbol}: {e}")
    
    print("\n✅ Decision engine testing completed")

if __name__ == '__main__':
    main()
