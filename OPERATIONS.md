# 🚀 Stock Prediction System - Operations Manual

## 📋 Daily Operations (Post-Close ET)

### 1. Data Refresh
```bash
# Refresh all symbol data
python refresh_all_data.py

# Or refresh specific symbols
python -m src.collect_prices_twelve --symbols AAPL,MSFT,UBER --mode daily
```

### 2. Generate Trading Decisions
```bash
# Generate decisions for all symbols (dry run first)
python -m src.decide_cli --symbols AAPL,MSFT,UBER,GOOGL,TSLA,NVDA,AMZN,META --asof TODAY --dryrun --validate

# If dry run looks good, generate real decisions
python -m src.decide_cli --symbols AAPL,MSFT,UBER,GOOGL,TSLA,NVDA,AMZN,META --asof TODAY
```

### 3. Health Check
```bash
python daily_health_check.py
```

### 4. Dashboard Monitoring
- **URL**: http://localhost:8501
- **Check**: All symbols showing predictions
- **Verify**: No error messages in logs

---

## 📊 Weekly Operations

### 1. Build Reliability Tables (Sunday)
```bash
python build_reliability_tables.py
```

### 2. Model Performance Review
```bash
# Check model performance vs baselines
python -c "
from src.snapshot import PredictionSnapshot
snap = PredictionSnapshot('artifacts')
for symbol in ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']:
    metrics = snap.compute_metrics(symbol, '1day', 250)
    print(f'{symbol}: {metrics}')
"
```

### 3. Data Quality Audit
```bash
# Check data completeness
python -c "
import pandas as pd
from pathlib import Path
for symbol in ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META']:
    df = pd.read_parquet(f'data/raw/{symbol}_1day.parquet')
    print(f'{symbol}: {len(df)} rows, last date: {df.index[-1]}')
"
```

---

## 🚨 Health Monitoring

### Green Status Indicators
- ✅ All symbols have fresh data (< 2 days old)
- ✅ All models loaded successfully
- ✅ Predictions generating for all symbols
- ✅ Dashboard accessible
- ✅ No critical errors in logs

### Amber Status Indicators
- ⚠️ Missing decision bundle by 16:22 ET
- ⚠️ Coverage drop ≥10pp vs 30-day median
- ⚠️ Data freshness > 2 days but < 7 days
- ⚠️ Some symbols showing warnings

### Red Status Indicators
- ❌ Model underperforms both baselines on 10d rolling
- ❌ Data freshness > 7 days
- ❌ Critical errors in logs
- ❌ Dashboard not accessible
- ❌ API rate limits exceeded

---

## 🔧 Troubleshooting

### Common Issues

#### 1. "Insufficient prediction history"
**Cause**: Not enough historical predictions for metrics calculation
**Fix**: 
```bash
python create_real_prediction_history.py
```

#### 2. "No scaler found" or "No trained models available"
**Cause**: Missing model artifacts
**Fix**:
```bash
python complete_training.py
```

#### 3. "API rate limit exceeded"
**Cause**: Too many API calls
**Fix**: Wait for rate limit reset, check API key validity

#### 4. "Parser error loading log"
**Cause**: Malformed CSV in prediction logs
**Fix**:
```bash
python fix_remaining_issues.py
```

#### 5. "LLM call failed"
**Cause**: OpenAI API issues or malformed payload
**Fix**: Check API key, review LLM payload builder

### Emergency Procedures

#### 1. System Down
```bash
# Restart dashboard
streamlit run app.py --server.headless true --server.port 8501

# Check logs
python daily_health_check.py
```

#### 2. Data Corruption
```bash
# Refresh all data
python refresh_all_data.py

# Regenerate predictions
python create_real_prediction_history.py
```

#### 3. Model Issues
```bash
# Retrain all models
python complete_training.py

# Verify models
python validate_release.py
```

---

## 📈 Performance Monitoring

### Key Metrics to Track

#### 1. Prediction Accuracy
- **Target**: > 55% accuracy on direction prediction
- **Method**: Compare predicted vs actual direction
- **Frequency**: Daily

#### 2. Confidence Calibration
- **Target**: Confidence correlates with actual accuracy
- **Method**: Bin predictions by confidence, check accuracy per bin
- **Frequency**: Weekly

#### 3. Model vs Baseline Performance
- **Target**: Model outperforms both flat and slope baselines
- **Method**: Compare MAE and Sharpe ratios
- **Frequency**: Weekly

#### 4. Data Quality
- **Target**: < 1% missing data, < 2 days old
- **Method**: Check data completeness and freshness
- **Frequency**: Daily

### Alert Thresholds

| Metric | Warning | Critical |
|--------|---------|----------|
| Data Age | > 2 days | > 7 days |
| Prediction Accuracy | < 50% | < 45% |
| Model vs Baseline | Underperforming | Significantly underperforming |
| API Errors | > 5% | > 10% |
| Missing Predictions | > 1 symbol | > 3 symbols |

---

## 🔄 Maintenance Schedule

### Daily (Post-Close ET)
- [ ] Run data refresh
- [ ] Generate trading decisions
- [ ] Check health status
- [ ] Review error logs

### Weekly (Sunday)
- [ ] Build reliability tables
- [ ] Review model performance
- [ ] Audit data quality
- [ ] Update documentation

### Monthly
- [ ] Retrain models with new data
- [ ] Review and update hyperparameters
- [ ] Analyze trading performance
- [ ] Update risk parameters

### Quarterly
- [ ] Full system audit
- [ ] Model architecture review
- [ ] Feature engineering updates
- [ ] Infrastructure scaling review

---

## 📞 Escalation Procedures

### Level 1: Automated Alerts
- System automatically retries failed operations
- Logs errors for review
- Sends notifications for critical issues

### Level 2: Manual Intervention
- Review error logs
- Run diagnostic scripts
- Apply standard fixes
- Escalate if unresolved

### Level 3: Emergency Response
- Contact system administrator
- Implement emergency procedures
- Consider system shutdown if necessary
- Document incident for post-mortem

---

## 📝 Logging and Documentation

### Log Files
- **Application Logs**: `logs/app.log`
- **Prediction Logs**: `artifacts/preds_log_*_1day.csv`
- **Decision Logs**: `artifacts/decisions/*.json`
- **Health Reports**: `artifacts/health_*.json`

### Documentation Updates
- Update this file when procedures change
- Document new issues and solutions
- Maintain runbook for common tasks
- Keep system architecture diagrams current

---

## 🎯 Success Metrics

### System Reliability
- **Uptime**: > 99.5%
- **Data Freshness**: < 2 days average
- **Prediction Generation**: 100% of symbols daily

### Trading Performance
- **Direction Accuracy**: > 55%
- **Confidence Calibration**: Well-calibrated
- **Risk Management**: Within defined limits

### Operational Excellence
- **Mean Time to Recovery**: < 1 hour
- **Automated Recovery**: > 90% of issues
- **Documentation Coverage**: 100% of procedures

---

**Last Updated**: 2025-09-27
**Version**: 1.0
**Next Review**: 2025-10-27
