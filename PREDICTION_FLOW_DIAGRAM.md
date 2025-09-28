# 🔄 StockPredictor Prediction Flow Diagram

## 📊 Complete Prediction Pipeline

```
Raw Data (OHLCV)
       ↓
Feature Engineering (28 features)
       ↓
LightGBM Model
       ↓
┌─────────────────────────────────────┐
│           PROBABILITY               │
│  P(up) = prob[0,1] (column 1)      │
│  P(down) = 1.0 - P(up)             │
│  Range: 0.0 to 1.0                 │
└─────────────────────────────────────┘
       ↓
Isotonic Calibration (optional)
       ↓
┌─────────────────────────────────────┐
│        EXPECTED RETURN              │
│  ret_p10, ret_p50, ret_p90 =       │
│    conformal_predictor()            │
│  expected_return = ret_p50          │
│  predicted_price = current × (1+r)  │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│         CONFIDENCE                  │
│  confidence = precision ×           │
│    uncertainty_mult ×               │
│    performance_mult                 │
│  Range: 0.0 to 1.0                 │
└─────────────────────────────────────┘
       ↓
┌─────────────────────────────────────┐
│      UNCERTAINTY BANDS              │
│  band_p10 = current × (1 + ret_p10) │
│  band_p50 = predicted_price         │
│  band_p90 = current × (1 + ret_p90) │
└─────────────────────────────────────┘
       ↓
Trading Decision Logic
```

## 🎯 Component Relationships

### **Probability Components**
```
P(up) + P(down) = 1.0
     ↓
Trading Signal Strength
```

### **Expected Return Components**
```
Conformal Prediction Bands
     ↓
ret_p50 (median) → expected_return
     ↓
predicted_price = current_price × (1 + expected_return)
```

### **Confidence Components**
```
Reliability (precision)
     ×
Uncertainty Multiplier (band width / ATR)
     ×
Performance Multiplier (model vs baseline)
     ↓
Final Confidence Score
```

## 🔄 Multi-Horizon Processing

```
Input Data
     ↓
┌─────────┬─────────┬─────────┐
│   h5    │   h10   │   h20   │
│ (5-day) │(10-day)│(20-day) │
└─────────┴─────────┴─────────┘
     ↓         ↓         ↓
Same Process for Each Horizon
     ↓         ↓         ↓
┌─────────┬─────────┬─────────┐
│ P(up)   │ P(up)   │ P(up)   │
│ P(down) │ P(down) │ P(down) │
│ Exp Δ   │ Exp Δ   │ Exp Δ   │
│ Conf    │ Conf    │ Conf    │
└─────────┴─────────┴─────────┘
```

## 🚨 Error Handling & Fallbacks

### **Probability Extraction**
```
LightGBM Output
     ↓
┌─────────────────────────────────────┐
│ if 2D array: prob[0,1]              │
│ elif 1D array: prob[1]              │
│ else: logistic(prob[0])             │
└─────────────────────────────────────┘
     ↓
Clamp to [0.001, 0.999]
```

### **Expected Return Calculation**
```
Conformal Predictor
     ↓
┌─────────────────────────────────────┐
│ if available: ret_p50               │
│ else: (p_up - 0.5) × 2 × 0.006     │
└─────────────────────────────────────┘
```

### **Confidence Calculation**
```
Multi-Factor Calculation
     ↓
┌─────────────────────────────────────┐
│ if error: fallback confidence       │
│ else: precision × uncertainty × perf│
└─────────────────────────────────────┘
     ↓
Clamp to [0.0, 1.0]
```

## 📊 Data Flow Summary

1. **Input**: Real-time OHLCV data
2. **Features**: 28 standardized technical indicators
3. **Model**: LightGBM classifier with calibration
4. **Uncertainty**: Conformal prediction bands
5. **Confidence**: Multi-factor reliability scoring
6. **Output**: P(up), P(down), Expected Δ, Confidence

## 🎯 Key Validation Points

- ✅ P(up) + P(down) = 1.0
- ✅ 0.0 ≤ Confidence ≤ 1.0
- ✅ P10 ≤ P50 ≤ P90 (band ordering)
- ✅ Predicted price = Current × (1 + expected_return)
- ✅ Non-flat probabilities (not 50/50)
- ✅ Non-zero confidence (not 0.0)

---

*This diagram shows the complete flow from raw data to final prediction components, including error handling and validation points.*
