# 🚀 Quick Start Guide

## What You Need

1. **Alpha Vantage API Key** (free)
2. **5 minutes** to set up

## Step 1: Get API Key

1. Go to https://www.alphavantage.co/support/#api-key
2. Sign up (free)
3. Get your API key

## Step 2: Set API Key

**Windows PowerShell:**
```powershell
$env:ALPHAVANTAGE_API_KEY='YOUR_KEY_HERE'
```

**Windows CMD:**
```cmd
set ALPHAVANTAGE_API_KEY=YOUR_KEY_HERE
```

**Linux/Mac:**
```bash
export ALPHAVANTAGE_API_KEY='YOUR_KEY_HERE'
```

## Step 3: Run Setup

```bash
python setup_alpha_vantage.py
```

This will:
- ✅ Test your API key
- 📊 Collect 2 years of data for all symbols
- 🔍 Validate the data
- ⏰ Create daily update scripts

## Step 4: Start Dashboard

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## What You Get

- **5 working symbols**: AAPL, MSFT, UBER, GOOGL, TSLA
- **Real predictions**: ML models + LLM analysis
- **Live dashboard**: Streamlit interface
- **Automated updates**: Daily data collection

## Adding New Symbols

1. **Edit config**: Add symbol to `config/settings.yaml`
2. **Collect data**: `python -m src.collect_prices_av onboard`
3. **Train models**: `python train_all_symbols.py`
4. **Test**: Refresh dashboard

## Daily Maintenance

The system will automatically:
- Update data daily at 5:10 PM ET
- Detect new symbols
- Maintain data quality

## Troubleshooting

**No API key?**
```bash
python setup_alpha_vantage.py
```

**Missing data?**
```bash
python validate_data.py
```

**Dashboard not working?**
```bash
streamlit run app.py
```

## Next Steps

- Read `ONBOARDING_GUIDE.md` for detailed instructions
- Check `DATA_REQUIREMENTS.md` for data formats
- Review `HANDOFF_PACKAGE.md` for system overview

---

**That's it!** Your stock prediction system is ready to go. 🎉
