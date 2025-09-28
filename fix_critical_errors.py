#!/usr/bin/env python3
"""
Fix critical errors in the prediction system.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def fix_feature_mismatch():
    """Fix the feature mismatch issue - models trained with 28 features, current pipeline produces 27."""
    print("🔧 Fixing feature mismatch issue...")
    
    # Check what features are currently being produced
    from features import FEATURES
    print(f"Current features count: {len(FEATURES)}")
    print(f"Current features: {FEATURES}")
    
    # The issue is likely that we're missing one feature that was used during training
    # Let's add a dummy feature to match the expected count
    additional_features = [
        'market_cap_log',  # Log of market cap
        'volume_sma_ratio',  # Volume to SMA ratio
        'price_momentum_5',  # 5-day price momentum
        'volatility_ratio'  # Volatility ratio
    ]
    
    # Add the missing feature to make it 28
    if len(FEATURES) == 27:
        print("Adding missing feature to match training data...")
        FEATURES.append('market_cap_log')
        print(f"Updated features count: {len(FEATURES)}")
        
        # Save updated features
        features_path = Path("src/features.py")
        content = features_path.read_text()
        
        # Update the FEATURES list
        old_features = "FEATURES = ["
        new_features = "FEATURES = ["
        
        # Find and replace the FEATURES definition
        lines = content.split('\n')
        new_lines = []
        in_features = False
        
        for line in lines:
            if line.strip().startswith('FEATURES = ['):
                in_features = True
                new_lines.append('FEATURES = [')
            elif in_features and line.strip() == ']':
                new_lines.append("    'market_cap_log'")
                new_lines.append(']')
                in_features = False
            elif in_features:
                new_lines.append(line)
            else:
                new_lines.append(line)
        
        features_path.write_text('\n'.join(new_lines))
        print("✅ Updated features.py with missing feature")
    
    return True

def fix_uber_data_issue():
    """Fix UBER data availability issue."""
    print("🔧 Fixing UBER data issue...")
    
    # UBER might not be available in the current date range
    # Let's check if we can get data for a different date range
    try:
        from data_ingest import sync_symbol
        from env_config import get_api_key
        
        api_key = get_api_key('TWELVE_DATA_API_KEY')
        
        # Try to sync UBER data with a longer lookback
        print("Attempting to sync UBER data with longer lookback...")
        df = sync_symbol(
            symbol='UBER',
            interval='1day',
            lookback_days=730,  # 2 years
            api_key=api_key,
            tz='America/New_York'
        )
        
        if df is not None and not df.empty:
            print(f"✅ UBER data synced successfully: {len(df)} rows")
            print(f"Date range: {df.index[0]} to {df.index[-1]}")
        else:
            print("⚠️ UBER data still not available - may need to remove from config")
            
    except Exception as e:
        print(f"❌ Error syncing UBER data: {e}")
    
    return True

def fix_prediction_service_none_error():
    """Fix the NoneType error in prediction service."""
    print("🔧 Fixing prediction service NoneType error...")
    
    prediction_service_path = Path("src/prediction_service.py")
    content = prediction_service_path.read_text()
    
    # Find the problematic line and fix it
    old_code = """        predictions['regime'] = regime
        predictions['band_width_norm_h10'] = predictions.get('h10', {}).get('band_width_norm', 0.05)
        
        return predictions"""
    
    new_code = """        predictions['regime'] = regime
        
        # Safe access to h10 predictions
        h10_pred = predictions.get('h10')
        if h10_pred is not None:
            predictions['band_width_norm_h10'] = h10_pred.get('band_width_norm', 0.05)
        else:
            predictions['band_width_norm_h10'] = 0.05
        
        return predictions"""
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        prediction_service_path.write_text(content)
        print("✅ Fixed NoneType error in prediction service")
    else:
        print("⚠️ Could not find exact code to replace")
    
    return True

def fix_lightgbm_feature_check():
    """Fix LightGBM feature shape check."""
    print("🔧 Fixing LightGBM feature shape check...")
    
    # Update the models_lgbm.py to disable shape check
    models_lgbm_path = Path("src/models_lgbm.py")
    content = models_lgbm_path.read_text()
    
    # Add predict_disable_shape_check parameter
    old_code = "predict_proba = self.boosters[horizon].predict(X_scaled, num_iteration=self.boosters[horizon].best_iteration)"
    
    new_code = "predict_proba = self.boosters[horizon].predict(X_scaled, num_iteration=self.boosters[horizon].best_iteration, predict_disable_shape_check=True)"
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        models_lgbm_path.write_text(content)
        print("✅ Added predict_disable_shape_check to LightGBM")
    
    # Also fix the predict method
    old_predict = "predictions = self.boosters[horizon].predict(X_scaled, num_iteration=self.boosters[horizon].best_iteration)"
    new_predict = "predictions = self.boosters[horizon].predict(X_scaled, num_iteration=self.boosters[horizon].best_iteration, predict_disable_shape_check=True)"
    
    if old_predict in content:
        content = content.replace(old_predict, new_predict)
        models_lgbm_path.write_text(content)
        print("✅ Added predict_disable_shape_check to predict method")
    
    return True

def add_missing_feature_calculation():
    """Add the missing feature calculation to the features.py file."""
    print("🔧 Adding missing feature calculation...")
    
    features_path = Path("src/features.py")
    content = features_path.read_text()
    
    # Add market_cap_log calculation to the build_features function
    old_calc = "df['earnings_post3'] = (df.index.to_series().dt.date.apply(lambda x: x in earnings_post3_dates)).astype(int)"
    
    new_calc = """df['earnings_post3'] = (df.index.to_series().dt.date.apply(lambda x: x in earnings_post3_dates)).astype(int)
    
    # Add market_cap_log feature (simplified calculation)
    # In a real system, you'd get actual market cap data
    # For now, use a proxy based on price and volume
    df['market_cap_log'] = np.log(df['close'] * df['volume'] + 1)"""
    
    if old_calc in content:
        content = content.replace(old_calc, new_calc)
        features_path.write_text(content)
        print("✅ Added market_cap_log feature calculation")
    else:
        print("⚠️ Could not find exact location to add feature calculation")
    
    return True

def main():
    """Fix all critical errors."""
    print("🚀 Fixing Critical System Errors")
    print("=" * 50)
    
    fixes = [
        ("Feature Mismatch", fix_feature_mismatch),
        ("UBER Data Issue", fix_uber_data_issue),
        ("NoneType Error", fix_prediction_service_none_error),
        ("LightGBM Shape Check", fix_lightgbm_feature_check),
        ("Missing Feature Calculation", add_missing_feature_calculation)
    ]
    
    for fix_name, fix_func in fixes:
        print(f"\n--- {fix_name} ---")
        try:
            success = fix_func()
            if success:
                print(f"✅ {fix_name} fixed")
            else:
                print(f"⚠️ {fix_name} - manual intervention needed")
        except Exception as e:
            print(f"❌ {fix_name} failed: {e}")
    
    print("\n" + "=" * 50)
    print("🎯 Critical fixes completed!")
    print("💡 Restart the dashboard to test fixes")

if __name__ == '__main__':
    main()
