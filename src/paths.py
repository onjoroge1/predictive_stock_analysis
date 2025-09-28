#!/usr/bin/env python3
"""
Centralized path resolver to eliminate path drift between training and serving.
"""

import pathlib
import os

def repo_root():
    """Walk up until we find the app or models folder."""
    p = pathlib.Path(__file__).resolve()
    for _ in range(8):
        if (p / "models" / "checkpoints").exists() or (p / "app.py").exists():
            return p
        p = p.parent
    return pathlib.Path.cwd()

def p_models():
    """Models checkpoints directory."""
    return repo_root() / "models" / "checkpoints"

def p_data_raw():
    """Raw data directory."""
    return repo_root() / "data" / "raw"

def p_news_parsed():
    """Parsed news directory."""
    return repo_root() / "news" / "parsed"

def p_artifacts():
    """Artifacts directory."""
    return repo_root() / "artifacts"

def p_config():
    """Config directory."""
    return repo_root() / "config"

def p_decisions():
    """Decisions directory."""
    return repo_root() / "decisions"

# Convenience functions for common paths
def model_path(symbol, horizon, model_type="lgbm"):
    """Get model file path."""
    if model_type == "lgbm":
        return p_models() / f"lgbm_{symbol}_h{horizon}.txt"
    elif model_type == "calibrator":
        return p_models() / f"{symbol}_h{horizon}_calibrator.pkl"
    elif model_type == "conformal":
        return p_models() / f"{symbol}_h{horizon}_conformal.pkl"
    elif model_type == "scaler":
        return p_models() / f"feature_scaler_{symbol}.pkl"

def data_path(symbol, interval="1day"):
    """Get data file path."""
    return p_data_raw() / f"{symbol}_{interval}.parquet"

def news_path(symbol, date):
    """Get news file path."""
    return p_news_parsed() / date / f"{symbol}.jsonl"

def fundamentals_path(symbol, date):
    """Get fundamentals file path."""
    return p_news_parsed() / date / f"{symbol}_fundamentals.json"

# Test function
def test_paths():
    """Test that all paths resolve correctly."""
    print(f"Repo root: {repo_root()}")
    print(f"Models: {p_models()}")
    print(f"Data raw: {p_data_raw()}")
    print(f"News parsed: {p_news_parsed()}")
    print(f"Artifacts: {p_artifacts()}")
    print(f"Config: {p_config()}")
    
    # Test model path
    print(f"NVDA h5 model: {model_path('NVDA', 5)}")
    print(f"NVDA scaler: {model_path('NVDA', 5, 'scaler')}")
    
    # Test data path
    print(f"NVDA data: {data_path('NVDA')}")

if __name__ == "__main__":
    test_paths()