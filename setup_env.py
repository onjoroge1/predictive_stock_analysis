#!/usr/bin/env python3
"""
Set up environment variables for the stock prediction system.
"""

import os
import sys

def setup_environment():
    """Set up environment variables."""
    print("🔧 Setting up environment variables...")
    
    # Set API keys from environment variables (secure)
    api_keys = {
        'TWELVE_DATA_API_KEY': os.getenv('TWELVE_DATA_API_KEY', ''),
        'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY', ''),
        'ALPHAVANTAGE_API_KEY': os.getenv('ALPHAVANTAGE_API_KEY', '')  # Optional
    }
    
    for key, value in api_keys.items():
        if not os.getenv(key):
            os.environ[key] = value
            print(f"✅ Set {key}")
        else:
            print(f"ℹ️ {key} already set")
    
    # Verify API keys
    print("\n📋 Current API Keys:")
    for key in api_keys.keys():
        value = os.getenv(key, 'NOT SET')
        if len(value) > 8:
            masked_value = value[:8] + '...'
        else:
            masked_value = value
        print(f"  {key}: {masked_value}")
    
    return True

def create_env_file():
    """Create a .env file template."""
    env_content = """# API Keys for Stock Prediction System
# Replace the placeholder values with your actual API keys

# Twelve Data API Key
TWELVE_DATA_API_KEY=your_twelve_data_api_key_here

# OpenAI API Key (for LLM integration)
OPENAI_API_KEY=your_openai_api_key_here

# Alpha Vantage API Key (optional)
ALPHAVANTAGE_API_KEY=your_alpha_vantage_api_key_here

# Environment settings
ENVIRONMENT=production
LOG_LEVEL=INFO
"""
    
    env_file = '.env'
    if not os.path.exists(env_file):
        with open(env_file, 'w') as f:
            f.write(env_content)
        print(f"✅ Created {env_file} template")
        print("📝 Please edit .env file and add your actual API keys")
    else:
        print(f"ℹ️ {env_file} already exists")

if __name__ == '__main__':
    setup_environment()
    create_env_file()
    
    print("\n🚀 Environment setup complete!")
    print("💡 To use .env file, install python-dotenv: pip install python-dotenv")
