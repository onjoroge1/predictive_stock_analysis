# Stock Prediction System - Comprehensive Documentation

## Table of Contents
1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Core Components](#core-components)
4. [Data Pipeline](#data-pipeline)
5. [Machine Learning Models](#machine-learning-models)
6. [Prediction Service](#prediction-service)
7. [Dashboard Interface](#dashboard-interface)
8. [Configuration](#configuration)
9. [Adding New Symbols](#adding-new-symbols)
10. [Training Pipeline](#training-pipeline)
11. [Performance Optimization](#performance-optimization)
12. [API Reference](#api-reference)
13. [Troubleshooting](#troubleshooting)

## System Overview

The Stock Prediction System is a sophisticated machine learning-powered platform that provides multi-horizon price forecasting with uncertainty quantification. The system combines Temporal Convolutional Networks (TCN) for regression path predictions and LightGBM for directional classification, utilizing walk-forward backtesting to ensure proper time-series validation.

### Key Features
- **Multi-horizon predictions**: Forecast 5, 10, and 20 trading days ahead
- **Dual model approach**: TCN for regression paths, LightGBM for directional classification
- **Uncertainty quantification**: Conformal prediction for confidence bands
- **Real-time data**: Twelve Data API integration with automatic caching
- **Walk-forward backtesting**: Proper time-series validation to avoid leakage
- **Interactive dashboard**: Streamlit web interface for visualization
- **Comprehensive features**: 50+ technical indicators and market regime detection

## Architecture

### High-Level Architecture
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  Feature Engine │    │  ML Models      │
│                 │    │                 │    │                 │
│ • Twelve Data   │───▶│ • Technical     │───▶│ • TCN (Regression)│
│ • Alpha Vantage │    │   Indicators    │    │ • LightGBM (Class)│
│ • News APIs     │    │ • Market Regime │    │ • Conformal Pred │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Cache    │    │  Feature Cache  │    │  Model Storage  │
│                 │    │                 │    │                 │
│ • Parquet Files │    │ • Scaled Features│    │ • Pickle Files  │
│ • Incremental   │    │ • Feature Manifests│   │ • Model Checkpoints│
│   Updates       │    │ • Validation    │    │ • Calibrators   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 ▼
                    ┌─────────────────┐
                    │ Prediction      │
                    │ Service         │
                    │                 │
                    │ • Real-time     │
                    │   Predictions   │
                    │ • Decision      │
                    │   Engine        │
                    │ • Uncertainty   │
                    │   Quantification│
                    └─────────────────┘
                                 │
                                 ▼
                    ┌─────────────────┐
                    │ Streamlit       │
                    │ Dashboard       │
                    │                 │
                    │ • Live Forecasts│
                    │ • Backtest      │
                    │ • Health Monitor│
                    │ • Interactive   │
                    │   Charts        │
                    └─────────────────┘
```

### Component Interaction Flow
1. **Data Ingestion**: Fetch market data from APIs with caching
2. **Feature Engineering**: Generate technical indicators and market features
3. **Model Training**: Train TCN and LightGBM models with walk-forward validation
4. **Prediction Generation**: Generate real-time predictions with uncertainty
5. **Decision Making**: Apply decision rules and risk management
6. **Visualization**: Display results in interactive dashboard

## Core Components

### 1. Data Ingestion (`src/data_ingest.py`)

**Purpose**: Handles data fetching from external APIs with rate limiting, caching, and timezone alignment.

**Key Classes**:
- `TwelveDataClient`: API client with rate limiting
- `sync_symbol()`: Incremental data synchronization
- `load_cached_data()`: Load cached market data
- `save_cached_data()`: Save data to cache

**Features**:
- Rate limiting (10 requests/second)
- Incremental updates (only fetch new data)
- Timezone alignment (America/New_York)
- Data validation and cleaning
- Parquet file caching

### 2. Feature Engineering (`src/features.py`)

**Purpose**: Generates 50+ technical indicators including returns, linear regression slopes, and market regime detection.

**Key Functions**:
- `build_features()`: Main feature generation function
- `_rsi()`: Relative Strength Index calculation
- `_macd()`: MACD indicator calculation
- `_linreg_features()`: Linear regression slope and R²
- `FeatureEngine`: Class-based feature engineering

**Feature Categories**:
- **Returns**: 1, 3, 5, 10, 20-day returns
- **Technical Indicators**: RSI, MACD, Bollinger Bands
- **Volume Features**: Signed money flow, VWAP deviation
- **Volatility**: ATR, realized volatility
- **Market Features**: Beta vs SPY, sector beta
- **Time Features**: Day-of-week, earnings flags

### 3. Label Generation (`src/labels.py`)

**Purpose**: Creates multi-horizon prediction targets for both regression and classification tasks.

**Key Functions**:
- `make_labels()`: Generate labels for all horizons
- `make_path_labels()`: Generate path-based labels for TCN
- `validate_labels()`: Validate label quality

**Label Types**:
- **Regression**: Future returns (close_{t+h}/close_t - 1)
- **Classification**: Direction (up/down) with probability
- **Horizons**: 5, 10, 20 trading days

### 4. Machine Learning Models

#### TCN Model (`src/models_tcn.py`)
**Purpose**: Temporal Convolutional Network for regression path predictions.

**Architecture**:
- Dilated convolutions for temporal modeling
- Multiple channels: [32, 64, 64]
- Kernel size: 5
- Dropout: 0.1
- Output: Regression predictions

**Training**:
- Adam optimizer
- Learning rate: 0.001
- Early stopping patience: 6
- Gradient clipping: max_norm=1.0

#### LightGBM Model (`src/models_lgbm.py`)
**Purpose**: Gradient boosting for directional classification with probability calibration.

**Configuration**:
- N estimators: 600
- Learning rate: 0.03
- Subsample: 0.8
- Column sample by tree: 0.8
- Output: Classification probabilities

**Features**:
- Probability calibration using Platt scaling
- Feature importance analysis
- Multi-horizon support

### 5. Conformal Prediction (`src/conformal.py`)

**Purpose**: Implements conformal prediction for confidence bands around forecasts.

**Methods**:
- Split conformal prediction
- Calibration window: 750 bars
- Quantiles: [0.1, 0.5, 0.9]
- Uncertainty quantification

### 6. Backtesting (`src/backtest.py`)

**Purpose**: Walk-forward backtesting for proper time-series validation.

**Features**:
- Walk-forward validation
- Fold length: 750 bars (~3 years)
- Refit frequency: 60 bars (~quarterly)
- Minimum training data: 1500 bars (~6 years)
- Performance metrics calculation

## Data Pipeline

### Data Flow
1. **API Data Fetching**
   - Twelve Data API for OHLCV data
   - Rate limiting and error handling
   - Incremental updates

2. **Data Processing**
   - Timezone alignment
   - Missing data handling
   - Data validation

3. **Feature Generation**
   - Technical indicator calculation
   - Market regime detection
   - Feature scaling and normalization

4. **Label Creation**
   - Multi-horizon target generation
   - Classification and regression labels
   - Label validation

5. **Model Training**
   - Walk-forward validation
   - Hyperparameter optimization
   - Model persistence

### Data Storage
- **Raw Data**: `data/raw/{SYMBOL}_{INTERVAL}.parquet`
- **Processed Features**: `data/proc/{SYMBOL}_features.parquet`
- **Model Checkpoints**: `models/checkpoints/`
- **Scalers**: `models/scalers/`
- **Artifacts**: `artifacts/`

## Machine Learning Models

### Model Architecture

#### TCN (Temporal Convolutional Network)
```python
class TCNRegressor(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size, dropout, output_size):
        # Dilated convolutions for temporal modeling
        # Multiple residual blocks
        # Dropout for regularization
```

#### LightGBM (Gradient Boosting)
```python
class LGBMDirectionModel:
    def __init__(self, config):
        # Multi-horizon classification
        # Probability calibration
        # Feature importance tracking
```

### Training Process
1. **Data Preparation**
   - Feature engineering
   - Label generation
   - Train/validation split

2. **Model Training**
   - TCN: PyTorch training loop
   - LightGBM: Scikit-learn interface
   - Early stopping and validation

3. **Model Evaluation**
   - Walk-forward backtesting
   - Performance metrics
   - Uncertainty quantification

4. **Model Persistence**
   - Save trained models
   - Save scalers and calibrators
   - Save metadata

## Prediction Service

### RealTimePredictionService (`src/prediction_service.py`)

**Purpose**: Production prediction service that integrates trained models with real-time data.

**Key Methods**:
- `get_live_predictions()`: Generate real-time predictions
- `health_check()`: Service health monitoring
- `get_available_symbols()`: List available symbols

**Features**:
- Model loading and caching
- Real-time feature generation
- Prediction aggregation
- Uncertainty quantification
- Decision engine integration

### Decision Engine (`src/decide.py`)

**Purpose**: Applies decision rules and risk management to predictions.

**Decision Factors**:
- Bullish probability threshold: 0.62
- Maximum band width multiplier: 1.25
- Market regime consideration
- Risk management rules

## Dashboard Interface

### Streamlit Dashboard (`app.py`)

**Purpose**: Interactive web interface for visualization and monitoring.

**Features**:
- **Live Forecasts**: Real-time predictions with confidence bands
- **Backtest Results**: Historical performance analysis
- **Health Monitor**: System status and model health
- **Interactive Charts**: Plotly-based visualizations

**Components**:
- Symbol selection
- Auto-refresh capability
- Fresh data fetching
- Debug information
- Performance metrics

### Chart Types
1. **Price Chart with Predictions**
   - Historical price data
   - Prediction paths
   - Confidence bands
   - Decision points

2. **Performance Metrics**
   - Accuracy scores
   - Sharpe ratios
   - Maximum drawdown
   - Win rates

3. **Model Health**
   - Coverage rates
   - Calibration quality
   - Feature importance
   - Prediction latency

## Configuration

### Settings File (`config/settings.yaml`)

```yaml
data:
  interval: "1day"
  history_days: 3650
  cache: true
  tz: "America/New_York"
  symbols: ["AAPL","MSFT","UBER","GOOGL","TSLA","NVDA","AMZN","META","SOFI"]

labels:
  horizons: [5, 10, 20]
  target: "future_return"

features:
  window: 128
  include:
    - returns
    - lr_slope_r2
    - rsi
    - macd
    - boll_bw
    - signed_money_flow
    - vwap_dev
    - atr_pct
    - realized_vol
    - market_beta
    - sector_beta
    - dow
    - post_earnings_flags

model:
  tcn:
    channels: [32, 64, 64]
    kernel_size: 5
    dropout: 0.1
    epochs: 50
    early_stopping_patience: 6
  lgbm:
    n_estimators: 600
    learning_rate: 0.03
    subsample: 0.8
    colsample_bytree: 0.8

backtest:
  split: "walk_forward"
  fold_length_bars: 750
  refit_every_bars: 60
  min_train_bars: 1500

conformal:
  method: "split"
  calibration_window_bars: 750
  quantiles: [0.1, 0.5, 0.9]

serve:
  refresh_cron: "15 16 * * 1-5"
  write_json: true
  out_dir: "artifacts"
  schema: "v1"

thresholds:
  bullish_prob: 0.62
  max_band_width_mult: 1.25

baselines:
  enabled: true
  lookback_bars: 250

sector_etfs:
  AAPL: "XLK"
  MSFT: "XLK"
  UBER: "XLI"
  GOOGL: "XLC"
  TSLA: "XLY"
```

## Adding New Symbols

### Current Process

1. **Update Configuration**
   ```yaml
   # In config/settings.yaml
   data:
     symbols: ["AAPL","MSFT","UBER","GOOGL","TSLA","NVDA","AMZN","META","SOFI","NEW_SYMBOL"]
   
   # Add sector ETF mapping
   sector_etfs:
     NEW_SYMBOL: "XLK"  # Technology sector
   ```

2. **Data Synchronization**
   ```python
   # Manual data sync
   from src.data_ingest import sync_symbol
   df = sync_symbol("NEW_SYMBOL", "1day", 750, api_key)
   ```

3. **Model Training**
   ```bash
   # Train models for new symbol
   python train_all_symbols.py
   # Or train specific symbol
   python src/train_simplified.py --symbols NEW_SYMBOL
   ```

4. **Verification**
   - Check model files in `models/checkpoints/`
   - Verify scaler files in `models/scalers/`
   - Test predictions in dashboard

### Automated Process (Recommended)

```python
def add_new_symbol(symbol: str, sector_etf: str = None):
    """Add new symbol to the system."""
    
    # 1. Update configuration
    update_config_symbols(symbol)
    if sector_etf:
        update_sector_mapping(symbol, sector_etf)
    
    # 2. Sync data
    df = sync_symbol(symbol, "1day", 750, api_key)
    
    # 3. Train models
    success = train_symbol_models(symbol, config)
    
    # 4. Verify
    if success:
        logger.info(f"Successfully added {symbol}")
        return True
    else:
        logger.error(f"Failed to add {symbol}")
        return False
```

## Training Pipeline

### Training Scripts

1. **`train_all_symbols.py`**: Train all symbols in configuration
2. **`train_lgbm_only.py`**: LightGBM-only training
3. **`src/train_simplified.py`**: Simplified training pipeline
4. **`src/train_per_symbol.py`**: Per-symbol training

### Training Process

1. **Data Preparation**
   ```python
   # Load and sync data
   df = sync_symbol(symbol, interval, lookback_days, api_key)
   
   # Build features
   features_df = build_features(df)
   
   # Generate labels
   labels_df = make_labels(df, horizons)
   ```

2. **Model Training**
   ```python
   # Train LightGBM models
   lgbm_model = train_lgbm_models(X_train, y_train, X_val, y_val, config)
   
   # Train TCN models (optional)
   tcn_model = train_tcn_models(X_train, y_train, X_val, y_val, config)
   ```

3. **Model Persistence**
   ```python
   # Save models
   lgbm_model.save_models(symbol, save_dir)
   tcn_model.save_models(symbol, save_dir)
   
   # Save scalers
   save_scaler(scaler, symbol, save_dir)
   ```

### Training Validation

- **Walk-forward validation**: Prevents data leakage
- **Performance metrics**: Accuracy, Sharpe ratio, max drawdown
- **Model calibration**: Probability calibration quality
- **Feature importance**: Model interpretability

## Performance Optimization

### Current Bottlenecks

1. **Data Loading**: Sequential API calls, limited caching
2. **Model Loading**: All models loaded at startup
3. **Feature Engineering**: Recomputing all features each time
4. **Memory Usage**: High memory footprint
5. **Dashboard Performance**: Full page reruns

### Optimization Strategies

#### 1. Data Caching
```python
@st.cache_data(ttl=300)  # 5-minute cache
def get_cached_market_data(symbol: str, lookback_days: int = 30):
    # Smart caching with TTL
    pass
```

#### 2. Lazy Model Loading
```python
class LazyModelLoader:
    def __init__(self):
        self._models = {}
    
    def get_model(self, symbol: str, horizon: str):
        key = f"{symbol}_{horizon}"
        if key not in self._models:
            self._models[key] = self._load_model(symbol, horizon)
        return self._models[key]
```

#### 3. Feature Caching
```python
@st.cache_data
def compute_features_incremental(df: pd.DataFrame, last_computed_idx: int):
    # Only compute features for new data points
    pass
```

#### 4. Async Processing
```python
async def async_prediction_pipeline(symbol: str):
    # Parallel data fetching and feature computation
    data_task = asyncio.create_task(fetch_data_async(symbol))
    features_task = asyncio.create_task(compute_features_async(symbol))
    
    data, features = await asyncio.gather(data_task, features_task)
    return await predict_async(data, features)
```

### Expected Performance Gains

- **60-80% faster predictions** with caching
- **50-70% lower memory usage** with lazy loading
- **90%+ cache hit rate** with smart caching
- **Sub-second dashboard response** with optimization

## API Reference

### Data Ingestion API

#### `sync_symbol(symbol, interval, lookback_days, api_key, tz)`
Synchronize data for a symbol with incremental updates.

**Parameters**:
- `symbol` (str): Stock symbol
- `interval` (str): Data interval (e.g., "1day")
- `lookback_days` (int): Days of historical data
- `api_key` (str): API key for data provider
- `tz` (str): Timezone (default: "America/New_York")

**Returns**: `pd.DataFrame` with OHLCV data

#### `load_cached_data(symbol, interval)`
Load cached market data.

**Parameters**:
- `symbol` (str): Stock symbol
- `interval` (str): Data interval

**Returns**: `pd.DataFrame` or `None`

### Feature Engineering API

#### `build_features(df, spy=None, sector=None, earnings_dates=None)`
Generate technical features from OHLCV data.

**Parameters**:
- `df` (pd.DataFrame): OHLCV data
- `spy` (pd.DataFrame, optional): SPY data for market beta
- `sector` (pd.DataFrame, optional): Sector ETF data
- `earnings_dates` (set, optional): Earnings dates

**Returns**: `pd.DataFrame` with features

### Model API

#### `get_live_predictions(symbol, fresh_data=True)`
Generate real-time predictions for a symbol.

**Parameters**:
- `symbol` (str): Stock symbol
- `fresh_data` (bool): Whether to fetch fresh data

**Returns**: `Dict` with predictions and metadata

#### `health_check()`
Check service health and model status.

**Returns**: `Dict` with health information

### Dashboard API

#### Streamlit Components
- `st.selectbox()`: Symbol selection
- `st.checkbox()`: Auto-refresh toggle
- `st.button()`: Manual refresh
- `st.spinner()`: Loading indicators
- `st.metric()`: Performance metrics

## Troubleshooting

### Common Issues

#### 1. No Prediction Data
**Symptoms**: Dashboard shows "No prediction data returned"
**Causes**:
- Missing trained models
- Insufficient market data
- Feature generation errors
- API connection issues

**Solutions**:
```bash
# Check model files
ls models/checkpoints/lgbm_*_h*.txt

# Verify data
python -c "from src.data_ingest import load_cached_data; print(load_cached_data('AAPL', '1day').shape)"

# Retrain models
python train_all_symbols.py
```

#### 2. Memory Issues
**Symptoms**: High memory usage, slow performance
**Causes**:
- All models loaded at startup
- Large DataFrames in memory
- No memory cleanup

**Solutions**:
```python
# Implement lazy loading
# Use memory monitoring
# Clear unused caches
```

#### 3. API Rate Limits
**Symptoms**: API request failures
**Causes**:
- Too many requests per second
- API key limits exceeded

**Solutions**:
```python
# Implement proper rate limiting
# Use caching to reduce API calls
# Monitor API usage
```

#### 4. Feature Generation Errors
**Symptoms**: Feature computation failures
**Causes**:
- Insufficient data
- Missing columns
- Calculation errors

**Solutions**:
```python
# Validate input data
# Check feature requirements
# Handle edge cases
```

### Debug Mode

Enable debug mode in the dashboard:
```python
# In app.py
if st.checkbox("Show debug info", key="debug_info"):
    st.write(f"Prediction data type: {type(prediction_data)}")
    if prediction_data:
        st.write(f"Keys in prediction data: {list(prediction_data.keys())}")
```

### Logging

Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Health Checks

Monitor system health:
```python
# Check service health
health = pred_service.health_check()
print(health)

# Check available symbols
symbols = pred_service.get_available_symbols()
print(symbols)
```

## Future Enhancements

### Planned Features
1. **Real-time News Integration**: Sentiment analysis from news
2. **Multi-timeframe Support**: 1min, 5min, 1hour intervals
3. **Portfolio Management**: Multi-symbol portfolio optimization
4. **Advanced Risk Management**: VaR, CVaR calculations
5. **Model Ensembling**: Combine multiple model types
6. **Automated Retraining**: Scheduled model updates
7. **API Endpoints**: REST API for external access
8. **Database Integration**: PostgreSQL for data storage
9. **Cloud Deployment**: AWS/GCP deployment options
10. **Mobile App**: React Native mobile interface

### Performance Improvements
1. **Distributed Computing**: Spark/Dask for large-scale processing
2. **GPU Acceleration**: CUDA support for TCN models
3. **Model Quantization**: Reduce model size and inference time
4. **Streaming Data**: Real-time data streaming
5. **Microservices**: Service-oriented architecture

### Monitoring and Observability
1. **Metrics Dashboard**: Prometheus/Grafana integration
2. **Alerting**: Slack/email notifications
3. **A/B Testing**: Model comparison framework
4. **Data Quality Monitoring**: Automated data validation
5. **Performance Profiling**: Detailed performance analysis

---

*This documentation is maintained alongside the codebase. For updates and contributions, please refer to the project repository.*
