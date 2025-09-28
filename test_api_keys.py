#!/usr/bin/env python3
"""
Test API keys to ensure they're working correctly.
"""

import sys
import os
import requests
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def test_twelve_data_api():
    """Test Twelve Data API key."""
    print("🧪 Testing Twelve Data API...")
    
    try:
        from env_config import get_api_key
        
        api_key = get_api_key('TWELVE_DATA_API_KEY')
        if not api_key or api_key == 'your_api_key_here':
            print("❌ No valid API key found")
            return False
        
        # Test API call
        url = "https://api.twelvedata.com/time_series"
        params = {
            'symbol': 'AAPL',
            'interval': '1day',
            'outputsize': 5,
            'apikey': api_key
        }
        
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if 'values' in data:
                print(f"✅ Twelve Data API working - got {len(data['values'])} data points")
                return True
            else:
                print(f"❌ API response error: {data}")
                return False
        else:
            print(f"❌ API request failed with status {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error testing Twelve Data API: {e}")
        return False

def test_openai_api():
    """Test OpenAI API key."""
    print("\n🧪 Testing OpenAI API...")
    
    try:
        from env_config import get_api_key
        
        api_key = get_api_key('OPENAI_API_KEY')
        if not api_key or api_key == 'your_openai_api_key_here':
            print("⚠️ No OpenAI API key configured (optional)")
            return True  # Not required for basic functionality
        
        # Test API call
        url = "https://api.openai.com/v1/models"
        headers = {
            'Authorization': f'Bearer {api_key}',
            'Content-Type': 'application/json'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if 'data' in data:
                print(f"✅ OpenAI API working - found {len(data['data'])} models")
                return True
            else:
                print(f"❌ OpenAI API response error: {data}")
                return False
        else:
            print(f"❌ OpenAI API request failed with status {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Error testing OpenAI API: {e}")
        return False

def main():
    """Test all API keys."""
    print("🚀 Testing API Keys")
    print("=" * 30)
    
    # Test Twelve Data API (required)
    twelve_data_ok = test_twelve_data_api()
    
    # Test OpenAI API (optional)
    openai_ok = test_openai_api()
    
    print("\n" + "=" * 30)
    print("📋 API Key Test Results:")
    print(f"Twelve Data API: {'✅ PASS' if twelve_data_ok else '❌ FAIL'}")
    print(f"OpenAI API: {'✅ PASS' if openai_ok else '⚠️ SKIP'}")
    
    if twelve_data_ok:
        print("\n🎉 Core API is working - system ready!")
        return True
    else:
        print("\n❌ Core API failed - check your API key")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
