#!/usr/bin/env python3
"""
Environment configuration for API keys.
"""

import os
from pathlib import Path

# API Keys Configuration - Use environment variables for security
API_KEYS = {
    'TWELVE_DATA_API_KEY': os.getenv('TWELVE_DATA_API_KEY', ''),
    'OPENAI_API_KEY': os.getenv('OPENAI_API_KEY', ''),
    # Add other API keys as needed
}

def get_api_key(key_name: str) -> str:
    """Get API key from environment variable or fallback to default."""
    return os.getenv(key_name, API_KEYS.get(key_name, ''))

def setup_environment():
    """Set up environment variables from API_KEYS if not already set."""
    for key, value in API_KEYS.items():
        if not os.getenv(key):
            os.environ[key] = value
            print(f"Set {key} from configuration")

def load_env_file(env_path: str = '.env'):
    """Load environment variables from .env file if it exists."""
    env_file = Path(env_path)
    if env_file.exists():
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()
        print(f"Loaded environment variables from {env_path}")
    else:
        print(f"No {env_path} file found, using defaults")

if __name__ == '__main__':
    # Set up environment
    setup_environment()
    load_env_file()
    
    # Print current API keys (masked for security)
    print("\nCurrent API Keys:")
    for key in ['TWELVE_DATA_API_KEY', 'OPENAI_API_KEY']:
        value = get_api_key(key)
        masked_value = value[:8] + '...' if len(value) > 8 else value
        print(f"{key}: {masked_value}")
