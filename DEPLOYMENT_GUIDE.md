# StockPredictor Deployment Guide

This guide covers deploying the StockPredictor system to production with daily data refresh automation.

## 🚀 Quick Deployment

### 1. GitHub Migration

```bash
# Run the setup script
python setup_git_repo.py
```

This will:
- Initialize Git repository
- Add all files to Git
- Create initial commit
- Push to GitHub
- Set up GitHub Actions CI/CD

### 2. Daily Data Refresh Setup

#### Option A: Automated Scheduling (Recommended)

**Linux (systemd):**
```bash
# Copy service file
sudo cp scripts/stockpredictor-refresh.service /etc/systemd/system/

# Enable and start service
sudo systemctl enable stockpredictor-refresh
sudo systemctl start stockpredictor-refresh

# Check status
sudo systemctl status stockpredictor-refresh
```

**Windows (Task Scheduler):**
```powershell
# Run as Administrator
.\scripts\setup_windows_task.ps1
```

#### Option B: Manual Refresh

```bash
# Run immediate refresh
python daily_data_refresh.py --run-now

# Run for specific symbol
python daily_data_refresh.py --run-now --symbol AAPL

# Start scheduler (runs continuously)
python daily_data_refresh.py --schedule
```

## 📊 Production Configuration

### 1. Environment Variables

Create `.env` file:
```bash
# API Keys
TWELVE_DATA_API_KEY=your_api_key_here

# Optional: Additional API keys
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_key
```

### 2. Production Settings

Edit `config/production.yaml`:
```yaml
data:
  interval: "1day"
  lookback_days: 750
  symbols: ["AAPL", "MSFT", "GOOGL", "TSLA", "NVDA", "AMZN", "META", "UBER"]

model:
  lgbm:
    learning_rate: 0.03
    n_estimators: 600
    max_depth: 6

scheduler:
  refresh_time: "22:30"  # 5:30 PM EST
  backup_time: "23:00"   # 6:00 PM EST
```

### 3. Logging Configuration

The system automatically creates logs in:
- `logs/daily_refresh.log` - Daily refresh operations
- `app.log` - Application logs

## 🔧 System Requirements

### Minimum Requirements
- **Python**: 3.9+
- **RAM**: 4GB
- **Storage**: 10GB
- **OS**: Linux, Windows, macOS

### Recommended for Production
- **Python**: 3.11
- **RAM**: 8GB+
- **Storage**: 50GB+ (for historical data)
- **OS**: Linux (Ubuntu 20.04+)
- **CPU**: 4+ cores

## 📈 Monitoring & Maintenance

### 1. Health Checks

```bash
# Check if predictions are working
python test_critical_fixes.py

# Check data freshness
python -c "
from src.prediction_service import get_prediction_service
svc = get_prediction_service()
result = svc.get_live_predictions('AAPL')
print('Current price:', result['current_price'])
print('Predictions:', len(result['predictions']))
"
```

### 2. Log Monitoring

```bash
# Monitor daily refresh logs
tail -f logs/daily_refresh.log

# Check for errors
grep "ERROR" logs/daily_refresh.log

# Check refresh status
grep "Daily Refresh Summary" logs/daily_refresh.log
```

### 3. Model Performance

```bash
# Retrain models if needed
python retrain_enhanced.py --symbol AAPL

# Validate all symbols
python daily_data_refresh.py --run-now
```

## 🚨 Troubleshooting

### Common Issues

1. **API Key Issues**
   ```bash
   # Test API key
   python test_api_keys.py
   ```

2. **Data Freshness Issues**
   ```bash
   # Force data refresh
   python daily_data_refresh.py --run-now --symbol AAPL
   ```

3. **Model Training Failures**
   ```bash
   # Check data availability
   python validate_data.py
   
   # Retrain with debug
   python retrain_enhanced.py --symbol AAPL
   ```

4. **Prediction Issues**
   ```bash
   # Run comprehensive tests
   python test_critical_fixes.py
   ```

### Log Analysis

```bash
# Check for specific errors
grep -i "error\|failed\|exception" logs/daily_refresh.log

# Check refresh timing
grep "Starting Daily Data Refresh" logs/daily_refresh.log

# Check model training
grep "Successfully trained" logs/daily_refresh.log
```

## 🔄 Backup & Recovery

### 1. Data Backup

```bash
# Backup model files
tar -czf models_backup_$(date +%Y%m%d).tar.gz models/

# Backup configuration
cp -r config/ config_backup_$(date +%Y%m%d)/
```

### 2. Recovery

```bash
# Restore models
tar -xzf models_backup_YYYYMMDD.tar.gz

# Restore configuration
cp -r config_backup_YYYYMMDD/* config/
```

## 📊 Performance Optimization

### 1. Model Caching

The system automatically caches:
- Trained models in `models/checkpoints/`
- Feature scalers in `models/scalers/`
- Conformal predictors in `models/checkpoints/`

### 2. Data Management

- Raw data stored in `data/raw/`
- Processed features in `data/proc/`
- Automatic cleanup of old data

### 3. Memory Optimization

- Models loaded on-demand
- Feature scaling optimized
- Efficient data structures

## 🔐 Security Considerations

1. **API Key Protection**
   - Store keys in environment variables
   - Never commit keys to Git
   - Use repository secrets in GitHub

2. **Access Control**
   - Limit file permissions
   - Use service accounts
   - Monitor access logs

3. **Data Privacy**
   - No personal data stored
   - Only market data collected
   - Secure data transmission

## 📞 Support

For deployment issues:
1. Check the troubleshooting guide
2. Review logs for errors
3. Create GitHub issue
4. Check system requirements

---

**Happy Trading! 📈**
