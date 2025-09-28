# 🚀 StockPredictor Quick Reference Card

## 📊 Core Prediction Components

| Component | Range | Description | Example |
|-----------|-------|-------------|---------|
| **P(up)** | 0.0 - 1.0 | Probability of upward movement | 0.5833 = 58.33% |
| **P(down)** | 0.0 - 1.0 | Probability of downward movement | 0.4167 = 41.67% |
| **Expected Delta** | -∞ to +∞ | Expected return percentage | 0.0000 = 0.0% |
| **Confidence** | 0.0 - 1.0 | Prediction reliability score | 0.7906 = 79.06% |

## 🎯 Signal Interpretation

### **P(up) Thresholds**
- **> 0.62**: Strong bullish signal
- **0.38 - 0.62**: Neutral/weak signal  
- **< 0.38**: Strong bearish signal

### **Confidence Levels**
- **> 0.7**: High confidence prediction
- **0.4 - 0.7**: Moderate confidence
- **< 0.4**: Low confidence prediction

### **Trading Decisions**
```python
if p_up >= 0.62 and confidence >= 0.35:
    decision = "BUY"
elif p_up <= 0.38 and confidence >= 0.35:
    decision = "SELL"
else:
    decision = "PASS"
```

## ⏰ Time Horizons

| Horizon | Days | Use Case | Characteristics |
|---------|------|----------|-----------------|
| **h5** | 5 | Day trading | High volatility, more noise |
| **h10** | 10 | Primary signals | Balanced noise vs signal |
| **h20** | 20 | Position sizing | Smooth trends, less noise |

## 📈 Uncertainty Bands

| Band | Description | Example |
|------|-------------|---------|
| **P10** | 10th percentile (lower bound) | $242.25 (-5.17%) |
| **P50** | 50th percentile (median) | $255.46 (0.00%) |
| **P90** | 90th percentile (upper bound) | $281.07 (+10.03%) |

## 🔍 Key Formulas

### **Probability Constraint**
```
P(up) + P(down) = 1.0
```

### **Expected Return to Price**
```
predicted_price = current_price × (1 + expected_return)
```

### **Band Width Normalization**
```
band_width_norm = (band_p90 - band_p10) / current_price
```

## ⚠️ Important Notes

- **Expected Return = 0.0% is VALID** - means no expected change
- **High P(up) + Low Confidence = Weak Signal** - unreliable prediction
- **Use h10 as Primary Signal** - most balanced horizon
- **Require Confidence > 0.35** - minimum threshold for trading

## 🚨 Common Issues (Fixed)

- ✅ **Flat 50% Probabilities**: Fixed - correct column mapping
- ✅ **Zero Confidence**: Fixed - multi-factor calculation  
- ✅ **Static Expected Returns**: Fixed - conformal prediction
- ✅ **Invalid Bands**: Fixed - return-space quantiles

## 📊 Example Output

```json
{
  "h10": {
    "probability_up": 0.5833,      // 58.33% chance of up
    "probability_down": 0.4167,    // 41.67% chance of down
    "expected_return": 0.0000,     // 0.0% expected change
    "predicted_price": 255.46,     // Same as current price
    "confidence": 0.7906,          // 79.06% confidence
    "band_p10": 242.25,            // Lower bound
    "band_p50": 255.46,            // Median
    "band_p90": 281.07             // Upper bound
  }
}
```

---
*For detailed explanations, see `PREDICTION_COMPONENTS_GUIDE.md`*
