# Stock Prediction System

A sophisticated ML-powered stock prediction system using Temporal Convolutional Networks (TCN) and LightGBM for multi-horizon forecasting with uncertainty quantification.

## 🚀 Features

- **Multi-horizon predictions**: Forecast 5, 10, and 20 bars ahead
- **Dual model approach**: TCN for regression paths, LightGBM for directional classification
- **Uncertainty quantification**: Conformal prediction for confidence bands
- **Real-time data**: Twelve Data API integration with automatic caching
- **Walk-forward backtesting**: Proper time-series validation to avoid leakage
- **Interactive dashboard**: Streamlit web interface for visualization
- **Comprehensive features**: 50+ technical indicators and market regime detection

## 📋 Prerequisites

- Python 3.8+
- Twelve Data API key (free tier available)
- 4GB+ RAM recommended for model training

## 🛠 Installation

1. **Clone and setup environment**:
```bash
git clone <repository-url>
cd stock-prediction-system
pip install -r requirements.txt
