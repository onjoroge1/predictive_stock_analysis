# 📊 Data Requirements for Stock Prediction System

## 🎯 Overview

The system needs three types of data:
1. **Stock Price Data** (OHLCV) - Primary data for technical analysis
2. **Fundamental Data** - Company financial metrics
3. **News Data** - Market sentiment and company news

## 📈 1. Stock Price Data (OHLCV)

### **Location**: `data/raw/`
### **Format**: Parquet files
### **Naming**: `{SYMBOL}_{INTERVAL}.parquet`

### **Required Columns**:
```python
columns = ['open', 'high', 'low', 'close', 'volume']
```

### **Data Requirements**:
- **Symbols**: AAPL, MSFT, UBER, GOOGL, TSLA, NVDA, AMZN, META
- **Interval**: 1day (daily data)
- **History**: Minimum 2 years (500+ trading days)
- **Timezone**: America/New_York
- **Index**: DatetimeIndex

### **Sample Data Structure**:
```
                                open       high         low   close      volume
2024-09-23 20:00:00-04:00  228.64999  229.35001  225.730000  227.37  43556100.0
2024-09-24 20:00:00-04:00  224.92999  227.28999  224.020004  226.37  42308700.0
2024-09-25 20:00:00-04:00  227.30000  228.50000  225.410000  227.52  36636700.0
```

### **Missing Data**:
- ❌ NVDA: No price data
- ❌ AMZN: No price data  
- ❌ META: No price data

---

## 💰 2. Fundamental Data

### **Location**: `news/parsed/{DATE}/`
### **Format**: JSON files
### **Naming**: `{SYMBOL}_fundamentals.json`

### **Required Fields**:
```json
{
  "market_cap": "3775840125000",
  "pe_ratio": "38.67",
  "peg_ratio": "2.461",
  "dividend_yield": "0.0039",
  "eps": "6.58",
  "revenue_ttm": "408624988000",
  "profit_margin": "0.243",
  "52_week_high": "259.18",
  "52_week_low": "168.8",
  "beta": "1.109",
  "sector": "TECHNOLOGY",
  "industry": "CONSUMER ELECTRONICS"
}
```

### **Data Requirements**:
- **Frequency**: Quarterly or annual updates
- **Coverage**: All symbols in system
- **Format**: String values (will be converted to float)

### **Missing Data**:
- ❌ MSFT: No fundamentals for recent dates
- ❌ UBER: No fundamentals for recent dates
- ❌ TSLA: No fundamentals for recent dates

---

## 📰 3. News Data

### **Location**: `news/parsed/{DATE}/`
### **Format**: JSONL files (one JSON object per line)
### **Naming**: `{SYMBOL}.jsonl`

### **Required Fields**:
```json
{
  "id": "av-96aeb068757d",
  "asof": "2025-09-25",
  "ts": "20250914T113039",
  "symbol": "AAPL",
  "src": "AlphaVantage",
  "headline": "Consumer Tech News...",
  "snippet": "Fed cut bets lifted stocks...",
  "tags": ["Technology", "Finance", "Economy - Monetary"],
  "sentiment": 0.046491,
  "url": "https://www.benzinga.com/..."
}
```

### **Data Requirements**:
- **Frequency**: Daily
- **Coverage**: All symbols
- **Sentiment**: Float between -1 and 1
- **Tags**: Array of relevant categories

### **Missing Data**:
- ❌ MSFT: No news for recent dates
- ❌ UBER: No news for recent dates
- ❌ TSLA: No news for recent dates

---

## 🚀 Data Collection Instructions

### **Step 1: Stock Price Data**
```bash
# Create directory structure
mkdir -p data/raw

# For each symbol, create parquet file with OHLCV data
# Example for NVDA:
python -c "
import pandas as pd
from datetime import datetime, timedelta

# Your data collection code here
# df should have columns: ['open', 'high', 'low', 'close', 'volume']
# df.index should be DatetimeIndex with timezone

df.to_parquet('data/raw/NVDA_1day.parquet')
"
```

### **Step 2: Fundamental Data**
```bash
# Create directory for date
mkdir -p news/parsed/2025-09-27

# Create fundamentals file for each symbol
# Example for NVDA:
echo '{
  "market_cap": "2000000000000",
  "pe_ratio": "45.2",
  "peg_ratio": "1.8",
  "dividend_yield": "0.001",
  "eps": "12.5",
  "revenue_ttm": "60000000000",
  "profit_margin": "0.35",
  "52_week_high": "950.0",
  "52_week_low": "400.0",
  "beta": "1.5",
  "sector": "TECHNOLOGY",
  "industry": "SEMICONDUCTORS"
}' > news/parsed/2025-09-27/NVDA_fundamentals.json
```

### **Step 3: News Data**
```bash
# Create news file for each symbol
# Example for NVDA:
echo '{"id": "news-001", "asof": "2025-09-27", "ts": "20250927T120000", "symbol": "NVDA", "src": "Manual", "headline": "NVIDIA Reports Strong Q3 Earnings", "snippet": "NVIDIA reported better than expected earnings...", "tags": ["Technology", "Earnings"], "sentiment": 0.8, "url": "https://example.com"}' > news/parsed/2025-09-27/NVDA.jsonl
```

---

## 📋 Data Sources

### **Recommended APIs**:
1. **Alpha Vantage** - Free tier available
2. **Yahoo Finance** - Free, good for historical data
3. **IEX Cloud** - Free tier available
4. **Twelve Data** - Free tier available
5. **Polygon.io** - Free tier available

### **Data Collection Scripts**:
- Use existing `src/data_ingest.py` for price data
- Use existing `src/ingest_alpha_vantage.py` for news/fundamentals
- Or create custom scripts for your data source

---

## ✅ Validation Checklist

### **Price Data**:
- [ ] All 8 symbols have parquet files
- [ ] Each file has 500+ rows
- [ ] Columns: open, high, low, close, volume
- [ ] DatetimeIndex with timezone
- [ ] No missing values in price columns

### **Fundamental Data**:
- [ ] All symbols have fundamentals JSON files
- [ ] All required fields present
- [ ] Values are strings (will be converted)
- [ ] Recent dates (within last 30 days)

### **News Data**:
- [ ] All symbols have news JSONL files
- [ ] Each line is valid JSON
- [ ] Sentiment values between -1 and 1
- [ ] Recent dates (within last 7 days)

---

## 🔧 Quick Fix Script

I can create a script to help you:
1. **Validate** existing data
2. **Identify** missing data
3. **Generate** sample data structures
4. **Test** data loading

Would you like me to create this validation script?

---

## 📞 Next Steps

1. **Identify your data source** (which API/service you want to use)
2. **Collect missing price data** for NVDA, AMZN, META
3. **Collect fundamental data** for all symbols
4. **Collect news data** for all symbols
5. **Run validation** to ensure data quality

The system will automatically detect and use the new data once it's in the correct format and location.
