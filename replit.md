# Overview

This is a sophisticated machine learning-powered stock prediction system that provides multi-horizon price forecasting with uncertainty quantification. The system combines Temporal Convolutional Networks (TCN) for regression path predictions and LightGBM for directional classification, utilizing walk-forward backtesting to ensure proper time-series validation. It features a real-time Streamlit dashboard for visualization and integrates with the Twelve Data API for live market data.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
The system uses a Streamlit-based web interface (`app.py`) that provides an interactive dashboard for stock prediction visualization. The dashboard displays real-time predictions, historical performance metrics, and interactive charts using Plotly for data visualization. The frontend maintains session state for prediction servers and auto-refresh capabilities.

## Backend Architecture
The core prediction system follows a modular architecture with distinct components:

### Data Pipeline
- **Data Ingestion** (`src/data_ingest.py`): Handles data fetching from Twelve Data API with rate limiting, caching, and timezone alignment
- **Feature Engineering** (`src/features.py`): Generates 50+ technical indicators including returns, linear regression slopes, and market regime detection
- **Label Generation** (`src/labels.py`): Creates multi-horizon prediction targets for both regression and classification tasks

### Machine Learning Models
- **Dual Model Approach**: 
  - TCN Model (`src/models_tcn.py`): Temporal Convolutional Network for regression path predictions using dilated convolutions
  - LightGBM Model (`src/models_lgbm.py`): Gradient boosting for directional classification with probability calibration
- **Uncertainty Quantification** (`src/conformal.py`): Implements conformal prediction for confidence bands around forecasts

### Validation and Serving
- **Walk-Forward Backtesting** (`src/backtest.py`): Time-series proper validation to prevent data leakage
- **Real-time Serving** (`src/serve.py`): Production serving system for live predictions with model loading and metrics tracking

## Data Storage Solutions
The system uses a file-based storage approach:
- **Raw Data**: Parquet files for OHLCV data from API (`data/raw/`)
- **Processed Features**: Feature matrices stored as Parquet (`data/proc/`)
- **Model Artifacts**: PyTorch models, LightGBM checkpoints, and scalers (`models/`)
- **Predictions**: JSON format for latest forecasts and CSV for metrics history (`artifacts/`)

## Configuration Management
Uses YAML-based configuration (`config/settings.yaml`) for model parameters, backtesting settings, and feature engineering options. Environment variables handle sensitive API keys and symbol lists.

# External Dependencies

## Third-Party APIs
- **Twelve Data API**: Primary data source for real-time and historical OHLCV data with rate limiting and caching
- **API Key Management**: Environment variable-based configuration for secure API access

## Machine Learning Libraries
- **PyTorch**: Deep learning framework for TCN implementation
- **LightGBM**: Gradient boosting framework for directional predictions
- **scikit-learn**: Feature scaling, preprocessing, and model calibration

## Data Processing Stack
- **pandas**: Primary data manipulation and time-series handling
- **numpy**: Numerical computations and array operations
- **pyarrow**: Efficient Parquet file I/O for data persistence

## Web Interface Dependencies
- **Streamlit**: Web dashboard framework for interactive visualization
- **Plotly**: Advanced charting and visualization library for financial data
- **PyYAML**: Configuration file parsing

## Development and Logging
- **logging**: Built-in Python logging for system monitoring
- **datetime/pytz**: Timezone handling for market data alignment
- **pickle**: Model serialization and persistence