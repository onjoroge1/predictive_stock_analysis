# 🚨 Troubleshooting Guide - Stock Prediction System

**Quick solutions for common issues and problems**

---

## 🎯 **Quick Diagnostic Commands**

### **🔍 System Health Check**
```bash
# Comprehensive health check
python daily_health_check.py

# Test API connectivity
python test_api_keys.py

# Check prediction service
python -c "from src.prediction_service import RealTimePredictionService; service = RealTimePredictionService(); print('Models loaded:', len(service.models))"
```

---

## 🚨 **Common Issues & Solutions**

### **1. API Key Issues**

#### **Problem**: `{'code': 401, 'message': "The 'demo' API key is only used for initial familiarity..."`

**✅ Solution:**
```bash
# Check API key configuration
python -c "from env_config import get_api_key; print('API Key:', get_api_key('TWELVE_DATA_API_KEY')[:8] + '...')"

# Test API connectivity
python test_api_keys.py

# If still failing, check environment setup
python setup_env.py
```

**Root Cause**: System using demo API key instead of real key  
**Prevention**: Always use `env_config.py` for API key management

---

### **2. Feature Mismatch Errors**

#### **Problem**: `Feature mismatch! Extra in serving: {'market_cap_log'}`

**✅ Solution:**
```bash
# Retrain models with correct features
python retrain_models_fixed_features.py

# Verify feature alignment
python -c "from src.features import FEATURES; print('Features:', len(FEATURES))"
```

**Root Cause**: Models trained with different feature set than serving pipeline  
**Prevention**: Always validate feature alignment after changes

---

### **3. Data Issues**

#### **Problem**: `No data returned for SYMBOL: {'code': 400, 'message': 'No data is available...'}`

**✅ Solution:**
```bash
# Refresh data with longer lookback
python refresh_all_data.py

# Check data freshness
python daily_health_check.py

# Manual data sync for specific symbol
python -c "from src.data_ingest import sync_symbol; from env_config import get_api_key; sync_symbol('SYMBOL', '1day', 730, get_api_key('TWELVE_DATA_API_KEY'))"
```

**Root Cause**: Data not available for requested date range  
**Prevention**: Use longer lookback periods and regular data refresh

---

### **4. Model Loading Issues**

#### **Problem**: `Could not load models for SYMBOL: name 'models' is not defined`

**✅ Solution:**
```bash
# Fix model loading issues
python fix_critical_errors.py

# Check model files exist
ls models/checkpoints/lgbm_SYMBOL_*.txt

# Retrain models if missing
python retrain_models_fixed_features.py
```

**Root Cause**: Model files missing or corrupted  
**Prevention**: Regular model validation and backup procedures

---

### **5. Prediction Failures**

#### **Problem**: `Error generating prediction for SYMBOL: 'NoneType' object has no attribute 'get'`

**✅ Solution:**
```bash
# Fix NoneType errors
python fix_critical_errors.py

# Test individual symbol
python -c "from src.prediction_service import RealTimePredictionService; service = RealTimePredictionService(); print(service.get_live_predictions('SYMBOL'))"
```

**Root Cause**: Defensive programming missing for failed predictions  
**Prevention**: Always include null checks and error handling

---

### **6. Dashboard Issues**

#### **Problem**: Dashboard not loading or showing errors

**✅ Solution:**
```bash
# Restart dashboard
taskkill /f /im streamlit.exe
streamlit run app.py --server.headless true --server.port 8501

# Check for port conflicts
netstat -an | findstr 8501

# Clear Streamlit cache
streamlit cache clear
```

**Root Cause**: Port conflicts or cached errors  
**Prevention**: Use consistent port and clear cache regularly

---

### **7. CSV Parsing Errors**

#### **Problem**: `Parser error loading SYMBOL log: Error tokenizing data. C error: Expected 11 fields in line X, saw Y`

**✅ Solution:**
```bash
# This is a known issue with prediction logs
# Usually doesn't affect functionality
# Can be ignored unless causing crashes

# If critical, clear prediction logs
rm data/predictions/SYMBOL_predictions.csv
```

**Root Cause**: Nested JSON in prediction logs  
**Prevention**: Use proper CSV escaping for complex data

---

### **8. Conformal Predictor Issues**

#### **Problem**: `'dict' object has no attribute 'predict_quantiles'`

**✅ Solution:**
```bash
# This is a known issue - conformal predictors loaded as dicts
# System still works, just uses fallback uncertainty estimation
# Can be fixed in future enhancement

# Check if predictions still work
python -c "from src.prediction_service import RealTimePredictionService; service = RealTimePredictionService(); pred = service.get_live_predictions('AAPL'); print('Success:', 'predictions' in pred)"
```

**Root Cause**: Conformal predictors saved/loaded incorrectly  
**Prevention**: Proper object serialization for conformal predictors

---

## 🔧 **Emergency Procedures**

### **🚨 Complete System Reset**

If everything is broken:

```bash
# 1. Stop all services
taskkill /f /im streamlit.exe
taskkill /f /im python.exe

# 2. Fix critical errors
python fix_critical_errors.py

# 3. Retrain models
python retrain_models_fixed_features.py

# 4. Refresh data
python refresh_all_data.py

# 5. Test system
python daily_health_check.py

# 6. Start dashboard
streamlit run app.py --server.headless true --server.port 8501
```

### **🔄 Partial Reset**

If only some components are broken:

```bash
# Fix specific issues
python fix_critical_errors.py

# Test and restart
python daily_health_check.py
streamlit run app.py --server.headless true --server.port 8501
```

---

## 📊 **Diagnostic Checklist**

### **✅ System Health Checklist**

```bash
# Run all diagnostics
echo "=== API Keys ==="
python test_api_keys.py

echo "=== System Health ==="
python daily_health_check.py

echo "=== Prediction Test ==="
python -c "from src.prediction_service import RealTimePredictionService; service = RealTimePredictionService(); print('AAPL:', 'SUCCESS' if service.get_live_predictions('AAPL') else 'FAILED')"

echo "=== Dashboard Test ==="
curl -s http://localhost:8501 > /dev/null && echo "Dashboard: UP" || echo "Dashboard: DOWN"
```

### **📋 Expected Results**
- ✅ API Keys: Both Twelve Data and OpenAI working
- ✅ System Health: All systems healthy
- ✅ Predictions: SUCCESS for test symbol
- ✅ Dashboard: UP and accessible

---

## 🎯 **Prevention Strategies**

### **📅 Daily Maintenance**
```bash
# Daily health check
python daily_health_check.py

# Check data freshness
python -c "from src.data_ingest import load_cached_data; import pandas as pd; df = load_cached_data('AAPL', '1day'); print('Data age:', (pd.Timestamp.now() - df.index[-1]).days, 'days')"
```

### **📊 Weekly Maintenance**
```bash
# Refresh all data
python refresh_all_data.py

# Validate system
python validate_release.py

# Check model performance
python daily_health_check.py
```

### **🔧 Monthly Maintenance**
```bash
# Retrain models if needed
python retrain_models_fixed_features.py

# Update documentation
# Review system metrics
# Plan improvements
```

---

## 📞 **Support Information**

### **🔑 Key Files for Debugging**
- `daily_health_check.py` - System diagnostics
- `test_api_keys.py` - API connectivity
- `fix_critical_errors.py` - Error resolution
- `validate_release.py` - System validation

### **📊 Log Locations**
- **Application Logs**: Console output
- **Prediction Logs**: `data/predictions/`
- **Health Check Logs**: Console output
- **Error Logs**: Console output

### **🚨 Escalation Path**
1. **Level 1**: Run diagnostic commands
2. **Level 2**: Apply fix scripts
3. **Level 3**: Retrain models/refresh data
4. **Level 4**: Complete system reset
5. **Level 5**: Contact system architect

---

## 🎉 **Success Metrics**

### **✅ System Healthy When:**
- [ ] All diagnostic commands pass
- [ ] Predictions generated successfully
- [ ] Dashboard loads without errors
- [ ] API keys working
- [ ] Data fresh (< 2 days old)

### **🚀 System Optimal When:**
- [ ] Response times < 2 seconds
- [ ] No error messages in logs
- [ ] All symbols generating predictions
- [ ] LLM recommendations working
- [ ] Health check shows all green

---

**📅 Last Updated**: 2025-09-27  
**🎯 Status**: 🟢 **PRODUCTION READY**  
**🚨 Emergency**: Use complete system reset if all else fails!

---

*This troubleshooting guide provides quick solutions for common issues. Always start with diagnostic commands and work through the escalation path.*
