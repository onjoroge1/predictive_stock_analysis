# 🚀 Complete Symbol Onboarding Guide

## Overview

This guide walks you through adding new stock symbols to the prediction system, from data collection to live trading decisions.

## Prerequisites

- Alpha Vantage API key (free tier available)
- Python environment with required packages
- System already set up and running

## Quick Start

### 1. Get Alpha Vantage API Key

1. Go to https://www.alphavantage.co/support/#api-key
2. Sign up for a free account
3. Get your API key
4. Set it in your environment:

```bash
# Windows PowerShell
$env:ALPHAVANTAGE_API_KEY='YOUR_KEY'

# Windows CMD
set ALPHAVANTAGE_API_KEY=YOUR_KEY

# Linux/Mac
export ALPHAVANTAGE_API_KEY='YOUR_KEY'
```

### 2. Run Setup Script

```bash
python setup_alpha_vantage.py
```

This will:
- Test your API key
- Collect 2 years of data for all symbols
- Validate the data
- Create scheduling scripts

## Manual Symbol Addition

### Step 1: Add Symbol to Configuration

Edit `config/settings.yaml`:

```yaml
data:
  symbols:
  - AAPL
  - MSFT
  - UBER
  - GOOGL
  - TSLA
  - NVDA
  - AMZN
  - META
  - NEW_SYMBOL  # Add your symbol here
```

### Step 2: Collect Data

```bash
# Collect data for new symbols only
python -m src.collect_prices_av onboard

# Or collect data for all symbols
python -m src.collect_prices_av backfill
```

### Step 3: Train Models

```bash
# Train models for specific symbols
python -m src.train_simplified --symbols NEW_SYMBOL --interval 1day --bars 1500

# Or train all symbols
python train_all_symbols.py
```

### Step 4: Validate

```bash
python validate_data.py
```

### Step 5: Test Dashboard

```bash
streamlit run app.py
```

## Data Collection Commands

### Backfill (Full History)
```bash
python -m src.collect_prices_av backfill
```
- Collects 2 years of data for all symbols
- Use for initial setup or when adding many symbols

### Daily Update (Incremental)
```bash
python -m src.collect_prices_av daily
```
- Updates existing data with latest prices
- Use for daily maintenance

### Onboard New Symbols
```bash
python -m src.collect_prices_av onboard
```
- Detects new symbols in config
- Collects data only for new symbols

## Scheduling

### Windows Task Scheduler

1. Open Task Scheduler
2. Create Basic Task
3. Set trigger: Daily at 5:10 PM ET
4. Action: Start a program
   - Program: `python`
   - Arguments: `-m src.collect_prices_av daily`
   - Start in: Your project directory

### Linux/macOS Cron

```bash
# Edit crontab
crontab -e

# Add daily update (5:10 PM ET)
10 17 * * 1-5 cd /path/to/project && python -m src.collect_prices_av daily

# Add new symbol detection (5:05 PM ET)
05 17 * * 1-5 cd /path/to/project && python -m src.collect_prices_av onboard
```

## Data Requirements

### Stock Price Data
- **Format**: Parquet files in `data/raw/`
- **Naming**: `{SYMBOL}_1day.parquet`
- **Columns**: `date`, `open`, `high`, `low`, `close`, `volume`
- **History**: Minimum 500 trading days (2+ years recommended)

### Fundamental Data
- **Format**: JSON files in `news/parsed/{DATE}/`
- **Naming**: `{SYMBOL}_fundamentals.json`
- **Required fields**: `market_cap`, `pe_ratio`, `eps`, `revenue_ttm`, `profit_margin`

### News Data
- **Format**: JSONL files in `news/parsed/{DATE}/`
- **Naming**: `{SYMBOL}.jsonl`
- **Required fields**: `id`, `asof`, `symbol`, `headline`, `sentiment`

## Troubleshooting

### Rate Limiting
- Free tier: 5 calls/minute
- Script automatically handles rate limits with exponential backoff
- If you hit limits, wait and run again

### Missing Data
```bash
# Check what's missing
python validate_data.py

# Collect missing data
python -m src.collect_prices_av backfill
```

### Model Training Issues
```bash
# Check if data exists
python validate_data.py

# Retrain specific symbol
python -m src.train_simplified --symbols SYMBOL --interval 1day --bars 1500
```

### API Key Issues
```bash
# Test API key
python -c "import os; print('Key set:', bool(os.getenv('ALPHAVANTAGE_API_KEY')))"

# Test API connection
python setup_alpha_vantage.py
```

## Validation Checklist

Before considering a symbol "ready":

- [ ] Price data: 500+ trading days
- [ ] Fundamental data: Recent (within 30 days)
- [ ] News data: Recent (within 7 days)
- [ ] Models trained: LightGBM + scalers
- [ ] Dashboard shows symbol
- [ ] Predictions generated successfully
- [ ] No "insufficient prediction history" errors

## Scaling to Many Symbols

### Batch Processing
```bash
# Add multiple symbols to config
# Then run onboarding
python -m src.collect_prices_av onboard
python train_all_symbols.py
```

### Monitoring
```bash
# Daily health check
python validate_data.py

# Check system status
python -c "from src.prediction_service import RealTimePredictionService; print(RealTimePredictionService().health_check())"
```

## Advanced Configuration

### Custom Data Sources
Edit `src/collect_prices_av.py` to use different APIs:
- Yahoo Finance
- IEX Cloud
- Polygon.io
- Twelve Data

### Custom Features
Edit `src/features.py` to add new technical indicators.

### Custom Models
Edit `src/models_lgbm.py` and `src/models_tcn.py` for different ML models.

## Support

If you encounter issues:

1. Check the validation report: `python validate_data.py`
2. Check the logs in the terminal output
3. Verify your API key is working: `python setup_alpha_vantage.py`
4. Ensure all required packages are installed: `pip install -r requirements.txt`

## Example: Adding TSLA

```bash
# 1. Add to config
echo "  - TSLA" >> config/settings.yaml

# 2. Collect data
python -m src.collect_prices_av onboard

# 3. Train models
python -m src.train_simplified --symbols TSLA --interval 1day --bars 1500

# 4. Validate
python validate_data.py

# 5. Test
streamlit run app.py
```

The symbol should now appear in the dashboard and generate predictions!
