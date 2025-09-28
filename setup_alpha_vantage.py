#!/usr/bin/env python3
"""
Setup script for Alpha Vantage data collection.
This script helps you get started with the Alpha Vantage data pipeline.
"""

import os
import sys
import subprocess
from pathlib import Path

def check_api_key():
    """Check if Alpha Vantage API key is set."""
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        print("❌ ALPHAVANTAGE_API_KEY not set")
        print("\nTo get your free API key:")
        print("1. Go to https://www.alphavantage.co/support/#api-key")
        print("2. Sign up for a free account")
        print("3. Get your API key")
        print("\nThen set it in your environment:")
        print("Windows PowerShell: $env:ALPHAVANTAGE_API_KEY='YOUR_KEY'")
        print("Windows CMD: set ALPHAVANTAGE_API_KEY=YOUR_KEY")
        print("Linux/Mac: export ALPHAVANTAGE_API_KEY='YOUR_KEY'")
        return False
    else:
        print(f"✅ API key found: {api_key[:8]}...")
        return True

def test_api_connection():
    """Test API connection with a simple call."""
    print("\n🔍 Testing API connection...")
    
    try:
        # Test with a simple call
        import requests
        api_key = os.getenv("ALPHAVANTAGE_API_KEY")
        
        params = {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": "AAPL",
            "outputsize": "compact",
            "datatype": "json",
            "apikey": api_key,
        }
        
        response = requests.get("https://www.alphavantage.co/query", params=params, timeout=30)
        
        if response.status_code == 200:
            data = response.json()
            if "Note" in data:
                print("⚠️ Rate limited - this is normal for free tier")
                return True
            elif "Error Message" in data:
                print(f"❌ API Error: {data['Error Message']}")
                return False
            else:
                print("✅ API connection successful")
                return True
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False

def run_backfill():
    """Run the backfill process to collect 2 years of data."""
    print("\n📊 Starting data backfill...")
    print("This will collect 2 years of data for all symbols.")
    print("Note: Free tier has rate limits (5 calls/minute)")
    print("This may take several minutes...")
    
    try:
        result = subprocess.run([
            sys.executable, "-m", "src.collect_prices_av", "backfill"
        ], capture_output=True, text=True, timeout=1800)  # 30 minute timeout
        
        if result.returncode == 0:
            print("✅ Backfill completed successfully")
            print(result.stdout)
        else:
            print("❌ Backfill failed")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Backfill timed out (30 minutes)")
        print("This is normal for free tier due to rate limits")
        print("You can run it again to continue where it left off")
        return False
    except Exception as e:
        print(f"❌ Error running backfill: {e}")
        return False
    
    return True

def validate_data():
    """Validate the collected data."""
    print("\n🔍 Validating collected data...")
    
    try:
        result = subprocess.run([
            sys.executable, "validate_data.py"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Data validation completed")
            print(result.stdout)
        else:
            print("❌ Data validation failed")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error running validation: {e}")
        return False
    
    return True

def create_scheduler_script():
    """Create a Windows batch script for daily updates."""
    script_content = '''@echo off
REM Daily Alpha Vantage data update script
REM Run this daily after market close (5:10 PM ET)

echo Starting daily data update...
cd /d "%~dp0"

python -m src.collect_prices_av daily

echo Daily update completed.
pause
'''
    
    with open('daily_update.bat', 'w') as f:
        f.write(script_content)
    
    print("✅ Created 'daily_update.bat' for Windows Task Scheduler")
    print("   Schedule this to run daily at 5:10 PM ET")

def main():
    """Main setup function."""
    print("🚀 Alpha Vantage Data Collection Setup")
    print("=" * 50)
    
    # Step 1: Check API key
    if not check_api_key():
        print("\n❌ Setup failed: No API key")
        return False
    
    # Step 2: Test API connection
    if not test_api_connection():
        print("\n❌ Setup failed: API connection failed")
        return False
    
    # Step 3: Run backfill
    print("\n" + "=" * 50)
    print("📊 Data Collection")
    print("=" * 50)
    
    if not run_backfill():
        print("\n⚠️ Backfill had issues, but you can try again later")
        print("Run: python -m src.collect_prices_av backfill")
    
    # Step 4: Validate data
    print("\n" + "=" * 50)
    print("🔍 Data Validation")
    print("=" * 50)
    
    validate_data()
    
    # Step 5: Create scheduler script
    print("\n" + "=" * 50)
    print("⏰ Scheduling Setup")
    print("=" * 50)
    
    create_scheduler_script()
    
    print("\n" + "=" * 50)
    print("✅ Setup Complete!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Check the data validation results above")
    print("2. Set up Windows Task Scheduler to run 'daily_update.bat' daily")
    print("3. Test the system: streamlit run app.py")
    print("\nCommands:")
    print("- Backfill: python -m src.collect_prices_av backfill")
    print("- Daily update: python -m src.collect_prices_av daily")
    print("- New symbols: python -m src.collect_prices_av onboard")
    print("- Validate: python validate_data.py")

if __name__ == '__main__':
    main()
