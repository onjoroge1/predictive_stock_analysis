import os
import time
import json
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import logging
from typing import Dict, List, Optional
import traceback

try:
    from .utils import load_config, save_json, ensure_dirs, setup_logging
    from .data_ingest import sync_symbol
    from .features import FeatureEngine, build_sequences
    from .labels import make_labels
    from .models_lgbm import LGBMDirectionModel
    from .models_tcn import TCNModel
    from .conformal import MultiQuantileConformalPredictor
except ImportError:
    from utils import load_config, save_json, ensure_dirs, setup_logging
    from data_ingest import sync_symbol
    from features import FeatureEngine, build_sequences
    from labels import make_labels
    from models_lgbm import LGBMDirectionModel
    from models_tcn import TCNModel
    from conformal import MultiQuantileConformalPredictor

logger = logging.getLogger(__name__)

class PredictionServer:
    """Real-time prediction serving system."""
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        self.config = load_config(config_path)
        
        # Environment variables
        from env_config import get_api_key
        self.api_key = get_api_key('TWELVE_DATA_API_KEY')
        self.symbols = os.getenv('SYMBOLS', 'AAPL,MSFT,SPY,GOOGL,TSLA,UBER,SOFI,AMZN').split(',')
        
        # Initialize models
        self.lgbm_model = LGBMDirectionModel(self.config['model']['lgbm'])
        self.tcn_model = TCNModel(self.config['model']['tcn'])
        self.conformal_predictors = {}
        self.feature_engines = {}
        
        # Load models if they exist
        self.load_models()
        
        # Metrics tracking
        self.metrics_history = []
        
        ensure_dirs()
        
    def load_models(self):
        """Load pre-trained models from disk."""
        
        models_dir = "models/checkpoints"
        scalers_dir = "models/scalers"
        
        for symbol in self.symbols:
            try:
                # Load feature scaler
                feature_engine = FeatureEngine(self.config['features'])
                scaler_path = os.path.join(scalers_dir, f"{symbol}_scaler.pkl")
                
                if os.path.exists(scaler_path):
                    feature_engine.load_scaler(scaler_path)
                    self.feature_engines[symbol] = feature_engine
                    logger.info(f"Loaded feature scaler for {symbol}")
                
                # Load models for each horizon
                for h in self.config['labels']['horizons']:
                    horizon_name = f'h{h}'
                    
                    # Load LightGBM model
                    lgbm_path = os.path.join(models_dir, f"lgbm_{symbol}_{horizon_name}.txt")
                    if os.path.exists(lgbm_path):
                        self.lgbm_model.load_model(horizon_name, lgbm_path)
                        logger.info(f"Loaded LGBM model for {symbol} {horizon_name}")
                    
                    # Load TCN model
                    tcn_path = os.path.join(models_dir, f"tcn_{symbol}_{horizon_name}.pt")
                    if os.path.exists(tcn_path) and symbol in self.feature_engines:
                        # Get input size from feature engine
                        dummy_df = pd.DataFrame({'close': [100, 101, 102]}, 
                                              index=pd.date_range('2023-01-01', periods=3, freq='5min'))
                        dummy_features = self.feature_engines[symbol].build_features(dummy_df)
                        input_size = dummy_features.shape[1] if not dummy_features.empty else 50
                        
                        self.tcn_model.load_model(horizon_name, tcn_path, input_size)
                        logger.info(f"Loaded TCN model for {symbol} {horizon_name}")
                
                logger.info(f"Successfully loaded models for {symbol}")
                
            except Exception as e:
                logger.error(f"Error loading models for {symbol}: {e}")
    
    def get_latest_data(self, symbol: str, lookback_bars: int = 1000) -> pd.DataFrame:
        """Get latest data for symbol."""
        
        try:
            # Sync latest data
            df = sync_symbol(
                symbol=symbol,
                interval=self.config['data']['interval'],
                lookback_days=self.config['data']['history_days'],
                api_key=self.api_key,
                tz=self.config['data']['tz']
            )
            
            if df.empty:
                logger.error(f"No data retrieved for {symbol}")
                return pd.DataFrame()
            
            # Take last N bars for prediction
            return df.tail(lookback_bars)
            
        except Exception as e:
            logger.error(f"Error getting data for {symbol}: {e}")
            return pd.DataFrame()
    
    def generate_predictions(self, symbol: str, df: pd.DataFrame) -> Dict:
        """Generate predictions for a symbol."""
        
        if df.empty:
            return {}
        
        try:
            # Check if we have models for this symbol
            if symbol not in self.feature_engines:
                logger.warning(f"No feature scaler for {symbol}, using default")
                feature_engine = FeatureEngine(self.config['features'])
                # Quick fit on available data
                features_temp = feature_engine.build_features(df)
                if not features_temp.empty:
                    feature_engine.fit_scaler(features_temp)
                    self.feature_engines[symbol] = feature_engine
            
            feature_engine = self.feature_engines[symbol]
            
            # Build features
            features_df = feature_engine.build_features(df)
            
            if features_df.empty:
                logger.error(f"No features generated for {symbol}")
                return {}
            
            # Scale features
            features_scaled = feature_engine.transform_features(features_df)
            
            # Get last window for prediction
            window = self.config['features']['window']
            if len(features_scaled) < window:
                logger.warning(f"Insufficient data for {symbol}: {len(features_scaled)} < {window}")
                return {}
            
            last_features = features_scaled.tail(1)  # Last row for LightGBM
            last_sequence = features_scaled.tail(window).values.reshape(1, window, -1)  # Last window for TCN
            
            predictions = {
                'timestamp': pd.Timestamp(df.index[-1]).isoformat(),
                'symbol': symbol,
                'interval': self.config['data']['interval'],
                'current_price': float(df['close'].iloc[-1]),
                'horizons': self.config['labels']['horizons'],
                'predictions': {},
                'probabilities': {},
                'confidence_bands': {}
            }
            
            # Generate predictions for each horizon
            for h in self.config['labels']['horizons']:
                horizon_name = f'h{h}'
                horizon_predictions = {}
                
                # TCN regression prediction
                if horizon_name in self.tcn_model.models:
                    try:
                        tcn_pred = self.tcn_model.predict(last_sequence, horizon_name)
                        if len(tcn_pred) > 0:
                            # Convert return to price
                            current_price = df['close'].iloc[-1]
                            predicted_return = tcn_pred[0]
                            predicted_price = current_price * (1 + predicted_return)
                            
                            horizon_predictions['predicted_return'] = float(predicted_return)
                            horizon_predictions['predicted_price'] = float(predicted_price)
                    except Exception as e:
                        logger.error(f"TCN prediction error for {symbol} {horizon_name}: {e}")
                
                # LightGBM classification prediction
                if horizon_name in self.lgbm_model.models:
                    try:
                        prob_up = self.lgbm_model.predict_proba(last_features, horizon_name)
                        if len(prob_up) > 0:
                            predictions['probabilities'][f'{h}_bars_up'] = float(prob_up[0])
                    except Exception as e:
                        logger.error(f"LGBM prediction error for {symbol} {horizon_name}: {e}")
                
                if horizon_predictions:
                    predictions['predictions'][f'{h}_bars'] = horizon_predictions
            
            # Calculate regime indicators
            predictions['regime'] = self.calculate_regime_indicators(df, features_df)
            
            return predictions
            
        except Exception as e:
            logger.error(f"Error generating predictions for {symbol}: {e}")
            logger.error(traceback.format_exc())
            return {}
    
    def calculate_regime_indicators(self, df: pd.DataFrame, features_df: pd.DataFrame) -> Dict:
        """Calculate market regime indicators."""
        
        regime = {}
        
        try:
            # Volatility regime
            if 'realized_vol_20' in features_df.columns:
                recent_vol = features_df['realized_vol_20'].tail(10).mean()
                vol_percentile = features_df['realized_vol_20'].quantile(0.7)
                
                if recent_vol > vol_percentile:
                    regime['volatility'] = 'high'
                elif recent_vol < features_df['realized_vol_20'].quantile(0.3):
                    regime['volatility'] = 'low'
                else:
                    regime['volatility'] = 'medium'
            
            # Trend regime
            if 'lr_slope_20' in features_df.columns and 'lr_r2_20' in features_df.columns:
                slope = features_df['lr_slope_20'].iloc[-1]
                r2 = features_df['lr_r2_20'].iloc[-1]
                
                if r2 > 0.5:  # Strong trend
                    regime['trend'] = 'up' if slope > 0 else 'down'
                    regime['trend_strength'] = 'strong'
                else:
                    regime['trend'] = 'sideways'
                    regime['trend_strength'] = 'weak'
                
                regime['trend_r2'] = float(r2) if not np.isnan(r2) else 0.0
            
            # Market stress (based on large moves)
            returns = df['close'].pct_change().tail(20)
            large_moves = (np.abs(returns) > returns.std() * 2).sum()
            regime['stress_indicator'] = 'high' if large_moves > 5 else 'normal'
            
        except Exception as e:
            logger.error(f"Error calculating regime indicators: {e}")
        
        return regime
    
    def update_metrics(self, symbol: str, predictions: Dict):
        """Update performance metrics (placeholder for real implementation)."""
        
        # In a real implementation, this would compare predictions with actual outcomes
        # and update rolling metrics
        
        metrics_entry = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'symbol': symbol,
            'prediction_made': True,
            'horizons_predicted': len(predictions.get('predictions', {}))
        }
        
        self.metrics_history.append(metrics_entry)
        
        # Keep only recent metrics
        if len(self.metrics_history) > 1000:
            self.metrics_history = self.metrics_history[-1000:]
    
    def run_once(self, symbol: str) -> bool:
        """Run prediction for single symbol once."""
        
        try:
            # Get latest data
            df = self.get_latest_data(symbol)
            
            if df.empty:
                logger.error(f"No data available for {symbol}")
                return False
            
            # Generate predictions
            predictions = self.generate_predictions(symbol, df)
            
            if not predictions:
                logger.error(f"No predictions generated for {symbol}")
                return False
            
            # Save forecast
            forecast_path = f"artifacts/forecast_{symbol}.json"
            save_json(predictions, forecast_path)
            
            # Update metrics
            self.update_metrics(symbol, predictions)
            
            # Log status
            current_price = predictions.get('current_price', 0)
            prob_5min = predictions.get('probabilities', {}).get('5_bars_up', 0.5)
            regime = predictions.get('regime', {})
            
            logger.info(f"{symbol}: ${current_price:.2f}, P(5min up)={prob_5min:.3f}, "
                       f"Vol={regime.get('volatility', 'unknown')}, "
                       f"Trend={regime.get('trend', 'unknown')}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error in run_once for {symbol}: {e}")
            logger.error(traceback.format_exc())
            return False
    
    def run_continuous(self):
        """Run continuous prediction loop."""
        
        logger.info("Starting continuous prediction server")
        logger.info(f"Symbols: {self.symbols}")
        logger.info(f"Refresh interval: {self.config['serve']['refresh_seconds']} seconds")
        
        while True:
            try:
                start_time = time.time()
                
                # Run predictions for all symbols
                successful_predictions = 0
                for symbol in self.symbols:
                    if self.run_once(symbol):
                        successful_predictions += 1
                
                elapsed_time = time.time() - start_time
                
                logger.info(f"Prediction cycle completed: {successful_predictions}/{len(self.symbols)} "
                           f"symbols in {elapsed_time:.2f}s")
                
                # Save metrics
                if self.metrics_history:
                    metrics_df = pd.DataFrame(self.metrics_history[-100:])  # Last 100 entries
                    metrics_df.to_csv("artifacts/metrics.csv", index=False)
                
                # Sleep until next cycle
                sleep_time = max(0, self.config['serve']['refresh_seconds'] - elapsed_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
            except KeyboardInterrupt:
                logger.info("Shutting down prediction server")
                break
            except Exception as e:
                logger.error(f"Error in continuous loop: {e}")
                logger.error(traceback.format_exc())
                time.sleep(10)  # Wait before retrying

def main():
    """Main entry point for serving."""
    
    # Setup logging
    log_level = logging.DEBUG if os.getenv('DEBUG', '').lower() == 'true' else logging.INFO
    setup_logging(log_level)
    
    # Create server
    server = PredictionServer()
    
    # Run mode
    mode = os.getenv('MODE', 'once')
    
    if mode == 'continuous':
        server.run_continuous()
    else:
        # Run once for all symbols
        for symbol in server.symbols:
            server.run_once(symbol)

if __name__ == "__main__":
    main()
