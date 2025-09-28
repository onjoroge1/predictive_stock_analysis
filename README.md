# StockPredictor - AI-Powered Stock Prediction System

A comprehensive machine learning platform for stock price prediction using LightGBM, conformal prediction, and real-time data integration.

## 🚀 Features

- **Multi-Horizon Predictions**: 5, 10, and 20-day price forecasts
- **Advanced ML Models**: LightGBM with isotonic calibration
- **Uncertainty Quantification**: Conformal prediction with residual-based bands
- **Real-time Data**: Twelve Data API integration for live market data
- **Confidence Scoring**: Multi-factor confidence calculation
- **Automated Refresh**: Daily data collection and model retraining
- **Web Dashboard**: Streamlit-based visualization interface

## 📊 Prediction Components

- **P(Up)/P(Down)**: Directional probability with calibration
- **Expected Return**: Log-return based price predictions
- **Uncertainty Bands**: P10, P50, P90 quantiles in price space
- **Confidence Score**: Multi-factor reliability assessment

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/onjoroge1/predictive_stock_analysis.git
   cd predictive_stock_analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-scheduler.txt  # For daily refresh
   ```

3. **Set up environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

4. **Initialize the system**:
   ```bash
   python setup_env.py
   ```

## 🚀 Quick Start

1. **Train models for a symbol**:
   ```bash
   python retrain_enhanced.py --symbol AAPL
   ```

2. **Get live predictions**:
   ```bash
   python -c "from src.prediction_service import get_prediction_service; svc = get_prediction_service(); result = svc.get_live_predictions('AAPL'); print(result)"
   ```

3. **Launch web dashboard**:
   ```bash
   streamlit run app.py
   ```

## 📈 Daily Data Refresh

The system includes automated daily data collection and model retraining:

### Linux (systemd)
```bash
sudo cp scripts/stockpredictor-refresh.service /etc/systemd/system/
sudo systemctl enable stockpredictor-refresh
sudo systemctl start stockpredictor-refresh
```

### Windows (Task Scheduler)
```powershell
# Run as Administrator
.\scripts\setup_windows_task.ps1
```

### Manual refresh
```bash
python daily_data_refresh.py --run-now
```

## 🏗️ Architecture

```
src/
├── prediction_service.py    # Core prediction engine
├── models_lgbm.py          # LightGBM model wrapper
├── features.py             # Feature engineering
├── data_ingest.py          # Data collection
├── confidence_calculator_v2.py  # Confidence scoring
└── ...

config/
├── settings.yaml           # Main configuration
└── production.yaml         # Production settings

models/
├── checkpoints/            # Trained models
├── scalers/               # Feature scalers
└── calibrators/           # Probability calibrators
```

## 🔧 Configuration

Edit `config/settings.yaml` to customize:

- **Symbols**: List of stocks to track
- **Horizons**: Prediction timeframes
- **Features**: Technical indicators
- **Model Parameters**: LightGBM settings

## 📊 API Usage

```python
from src.prediction_service import get_prediction_service

# Initialize service
svc = get_prediction_service()

# Get predictions
result = svc.get_live_predictions('AAPL')

# Access prediction components
for horizon, pred in result['predictions'].items():
    print(f"{horizon}: P(up)={pred['probability_up']:.3f}, "
          f"Expected Return={pred['expected_return']:.4f}, "
          f"Confidence={pred['confidence']:.3f}")
```

## 🧪 Testing

Run comprehensive tests:

```bash
python test_critical_fixes.py      # Verify all fixes
python test_probability_fixes.py   # Test probability mapping
python test_log_return_fix.py      # Test log-return handling
```

## 📝 Data Sources

- **Market Data**: [Twelve Data API](https://twelvedata.com/)
- **Features**: 28 technical indicators
- **Horizons**: 5, 10, 20 trading days

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

This software is for educational and research purposes only. It is not intended for actual trading without proper risk management and validation. Past performance does not guarantee future results.

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Check the troubleshooting guide
- Review the documentation

---

**Built with ❤️ for the financial ML community**