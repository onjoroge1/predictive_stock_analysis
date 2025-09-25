"""
Production prediction service that integrates trained models with real-time data.
"""

import os
import sys
import logging
import yaml
import pickle
import json
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any

# Add src to path if needed
import sys
import os
src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

import data_ingest
from data_ingest import sync_symbol, load_cached_data
import features 
from features import build_features, FEATURES, load_feature_manifest
from models_lgbm import LGBMDirectionModel
from snapshot import PredictionSnapshot, BaselineModels, MetricsTracker
from conformal import MultiQuantileConformalPredictor
from decide import DecisionEngine

logger = logging.getLogger(__name__)

class RealTimePredictionService:
    """Production prediction service with real models and snapshotting."""
    
    def __init__(self, config_path: str = None):
        if config_path is None:
            # Find config relative to workspace root
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workspace_root = os.path.dirname(script_dir)
            config_path = os.path.join(workspace_root, "config", "settings.yaml")
        self.config = self._load_config(config_path)
        self.models = {}
        self.feature_engines = {}
        self.snapshot = PredictionSnapshot()
        self.metrics = MetricsTracker()
        self.decision_engine = DecisionEngine()
        
        # API key
        self.api_key = os.getenv('TWELVE_DATA_API_KEY', 'demo')
        
        # Load trained models
        self._load_trained_models()
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            # Return default config for daily data
            return {
                'data': {'interval': '1day', 'history_days': 3650, 'tz': 'America/New_York',
                        'symbols': ['AAPL', 'MSFT', 'UBER', 'GOOGL', 'TSLA', 'NVDA', 'AMZN', 'META', 'SOFI']},
                'labels': {'horizons': [5, 10, 20], 'target': 'future_return'},
                'features': {'window': 128},
                'thresholds': {'bullish_prob': 0.62, 'max_band_width_mult': 1.25}
            }
    
    def _load_trained_models(self):
        """Load trained models for available symbols."""
        symbols = self.config['data']['symbols']
        
        for symbol in symbols:
            try:
                models_dict = self._load_symbol_models(symbol)
                if models_dict:
                    self.models[symbol] = models_dict
                    logger.info(f"Loaded models for {symbol}")
            except Exception as e:
                logger.warning(f"Could not load models for {symbol}: {e}")
                
        logger.info(f"Loaded models for {len(self.models)} symbols")
        
        # Validate feature alignment
        self._validate_feature_alignment()
    
    def _validate_feature_alignment(self):
        """Validate that training and serving features are aligned."""
        alignment_errors = []
        
        for symbol in self.models:
            try:
                # Load feature manifest if available
                manifest_path = f"models/scalers/{symbol}_1day_features.pkl"
                if os.path.exists(manifest_path):
                    manifest = load_feature_manifest(manifest_path)
                    training_features = manifest['features']
                    
                    # Compare with expected features
                    if training_features != FEATURES:
                        missing_in_serving = set(training_features) - set(FEATURES)
                        extra_in_serving = set(FEATURES) - set(training_features)
                        
                        error_msg = f"{symbol}: Feature mismatch!"
                        if missing_in_serving:
                            error_msg += f" Missing in serving: {missing_in_serving}"
                        if extra_in_serving:
                            error_msg += f" Extra in serving: {extra_in_serving}"
                        
                        alignment_errors.append(error_msg)
                        logger.error(error_msg)
                    else:
                        logger.info(f"{symbol}: Feature alignment ✓ ({len(FEATURES)} features)")
                else:
                    logger.warning(f"{symbol}: No feature manifest found (training may be outdated)")
                    
            except Exception as e:
                logger.error(f"Feature alignment check failed for {symbol}: {e}")
        
        if alignment_errors:
            logger.error("=== CRITICAL: FEATURE ALIGNMENT ERRORS ===")
            for error in alignment_errors:
                logger.error(error)
            logger.error("HARD-FAIL: Removing misaligned models to prevent prediction errors")
            
            # Remove models with feature misalignment (hard-fail)
            symbols_to_remove = []
            for symbol in self.models:
                manifest_path = f"models/scalers/{symbol}_1day_features.pkl"
                if os.path.exists(manifest_path):
                    manifest = load_feature_manifest(manifest_path)
                    if manifest['features'] != FEATURES:
                        symbols_to_remove.append(symbol)
            
            for symbol in symbols_to_remove:
                logger.error(f"REMOVING {symbol} model due to feature mismatch")
                del self.models[symbol]
            
            if not self.models:
                logger.critical("NO MODELS REMAINING after feature alignment check! System disabled.")
        else:
            logger.info("✓ All loaded models have aligned features")
    
    def _load_symbol_models(self, symbol: str) -> Optional[Dict]:
        """Load trained models for a specific symbol."""
        
        # Construct absolute paths relative to workspace root
        script_dir = os.path.dirname(os.path.abspath(__file__))
        workspace_root = os.path.dirname(script_dir)
        
        # Load feature scaler (try per-symbol format first)
        scaler_path = os.path.join(workspace_root, "models", "scalers", f"{symbol}_1day_scaler.pkl")
        if not os.path.exists(scaler_path):
            # Fallback to old format
            scaler_path = os.path.join(workspace_root, "models", "checkpoints", f"feature_scaler_{symbol}.pkl")
            if not os.path.exists(scaler_path):
                logger.warning(f"No scaler found for {symbol} at {scaler_path}")
                return None
            
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        # Load LightGBM models and conformal predictors
        lgbm_model = LGBMDirectionModel(self.config.get('model', {}).get('lgbm', {}))
        conformal_predictors = {}
        horizons = self.config['labels']['horizons']
        loaded_horizons = []
        
        for h in horizons:
            horizon_name = f'h{h}'
            model_path = os.path.join(workspace_root, "models", "checkpoints", f"lgbm_{symbol}_{horizon_name}.txt")
            conformal_path = os.path.join(workspace_root, "models", "checkpoints", f"{symbol}_{horizon_name}_conformal.pkl")
            
            if os.path.exists(model_path):
                lgbm_model.load_model(horizon_name, model_path)
                loaded_horizons.append(horizon_name)
                
                # Load conformal predictor if available
                if os.path.exists(conformal_path):
                    with open(conformal_path, 'rb') as f:
                        conformal_predictors[horizon_name] = pickle.load(f)
                    logger.info(f"Loaded conformal predictor for {symbol} {horizon_name}")
        
        if not loaded_horizons:
            return None
            
        return {
            'scaler': scaler,
            'lgbm': lgbm_model,
            'conformal': conformal_predictors,
            'horizons': loaded_horizons,
            'feature_engine': None  # Will be created as needed
        }
    
    def get_live_predictions(self, symbol: str, fresh_data: bool = True) -> Optional[Dict[str, Any]]:
        """
        Get live predictions for a symbol with all the bells and whistles.
        
        Args:
            symbol: Stock symbol
            fresh_data: Whether to fetch fresh data from API
            
        Returns:
            Comprehensive prediction dictionary
        """
        
        if symbol not in self.models:
            logger.warning(f"No trained models available for {symbol}")
            return None
            
        try:
            # Get fresh or cached data
            if fresh_data:
                logger.info(f"Fetching fresh data for {symbol}")
                df = sync_symbol(
                    symbol=symbol,
                    interval=self.config['data']['interval'],
                    lookback_days=min(self.config['data']['history_days'], 365),  # Limit for speed
                    api_key=self.api_key,
                    tz=self.config['data']['tz']
                )
            else:
                df = load_cached_data(symbol, self.config['data']['interval'])
            
            if df is None or df.empty:
                logger.error(f"No data available for {symbol}")
                return None
                
            # Use recent data for prediction (last 200 bars)
            df_recent = df.tail(200).copy()
            current_price = float(df_recent['close'].iloc[-1])
            current_time = df_recent.index[-1]
            
            # Build features using new standardized function
            features_df = build_features(df_recent)
            
            if features_df.empty:
                logger.error(f"Failed to build features for {symbol}")
                return None
            
            # Scale features using trained scaler
            scaler = self.models[symbol]['scaler']
            features_scaled = pd.DataFrame(
                scaler.transform(features_df),
                index=features_df.index,
                columns=features_df.columns
            )
            
            # Get latest features for prediction
            latest_features = features_scaled.tail(1)
            
            if latest_features.empty:
                logger.error(f"No recent features available for {symbol}")
                return None
            
            # Generate predictions
            predictions = self._generate_predictions(symbol, latest_features, current_price)
            
            # Get baseline predictions
            baselines = BaselineModels.get_baseline_predictions(
                df_recent['close'], 
                self.config['labels']['horizons']
            )
            
            # Get recent metrics
            recent_metrics = self.metrics.compute_metrics(
                symbol, 
                self.config['data']['interval'], 
                lookback_bars=250
            )
            
            # Generate trading decision using LLM analysis
            trading_decision = None
            try:
                # Prepare model data for decision engine
                model_data = self._prepare_model_data_for_decision(predictions, recent_metrics, current_price)
                asof = current_time.strftime('%Y-%m-%d')
                
                decision_result = self.decision_engine.run_for_symbol(symbol, asof, model_data)
                
                # Extract decision and ensure enhanced format is properly placed for UI
                trading_decision = {
                    'decision': decision_result.get('decision', {}),
                    'context': {
                        'llm': decision_result.get('context', {}).get('llm', {})
                    },
                    'symbol': decision_result.get('symbol', symbol),
                    'asof': decision_result.get('asof', asof)
                }
                
                logger.info(f"Generated trading decision for {symbol}: {decision_result.get('decision', {}).get('decision', 'N/A')}")
                
            except Exception as e:
                logger.error(f"Trading decision failed for {symbol}: {e}")
                # Provide a normalized fallback decision object (ai_trade.v1 format)
                trading_decision = {
                    "decision": {
                        "decision": "PASS",
                        "size": 0.0,
                        "reason": "system_error",
                        "details": str(e)
                    },
                    "context": {
                        "llm": {
                            "schema": "ai_trade.v1",
                            "action": "PASS",
                            "entry_price": current_price,
                            "stop_loss": None,
                            "take_profit": None,
                            "confidence": 0.0,
                            "uncertainty": "HIGH",
                            "risk_reward": None,
                            "rationales": [f"System error: {str(e)[:100]}"],
                            "risk_flags": ["system_error"]
                        }
                    }
                }

            # Compile comprehensive result
            result = {
                'symbol': symbol,
                'timestamp': current_time.isoformat(),
                'current_price': current_price,
                'interval': self.config['data']['interval'],
                'horizons': self.config['labels']['horizons'],
                'predictions': predictions,
                'baselines': baselines,
                'metrics': recent_metrics,
                'trading_decision': trading_decision,
                'data_freshness': 'live' if fresh_data else 'cached',
                'model_version': 'v1',
                'schema': 'v1'
            }
            
            # Log prediction for non-repainting evaluation
            self.snapshot.log_prediction(
                symbol=symbol,
                interval=self.config['data']['interval'],
                timestamp=current_time,
                close_price=current_price,
                predictions=predictions
            )
            
            # Save forecast JSON for dashboard
            self.snapshot.save_forecast_json(
                symbol=symbol,
                interval=self.config['data']['interval'],
                forecast_data=result
            )
            
            logger.info(f"Generated live predictions for {symbol} at ${current_price:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"Error generating predictions for {symbol}: {e}", exc_info=True)
            return None
    
    def _generate_predictions(self, symbol: str, features: pd.DataFrame, current_price: float) -> Dict[str, Any]:
        """Generate predictions for all horizons."""
        
        predictions = {}
        models = self.models[symbol]
        
        for horizon in models['horizons']:
            try:
                # Get LightGBM predictions
                prob = models['lgbm'].predict_proba(features, horizon)
                direction = models['lgbm'].predict(features, horizon)
                
                prob_up = float(prob[0]) if len(prob) > 0 else 0.5
                dir_pred = int(direction[0]) if len(direction) > 0 else 0
                confidence = abs(prob_up - 0.5) * 2
                
                # Estimate price change based on probability
                # This is a simple heuristic - could be improved with regression models
                expected_return = (prob_up - 0.5) * 0.05  # Scale factor for daily moves
                predicted_price = current_price * (1 + expected_return)
                
                # Generate uncertainty bands using trained conformal predictors
                conformal_predictor = models.get('conformal', {}).get(horizon)
                if conformal_predictor:
                    # Use real conformal prediction bands
                    quantile_predictions = conformal_predictor.predict_quantiles(
                        np.array([prob_up]), horizon
                    )
                    band_p10 = predicted_price * (1 + quantile_predictions[0.1][0]) if 0.1 in quantile_predictions else predicted_price * 0.98
                    band_p50 = predicted_price * (1 + quantile_predictions[0.5][0]) if 0.5 in quantile_predictions else predicted_price
                    band_p90 = predicted_price * (1 + quantile_predictions[0.9][0]) if 0.9 in quantile_predictions else predicted_price * 1.02
                else:
                    # Fallback to volatility-based estimate
                    volatility_estimate = 0.02  # 2% daily volatility estimate
                    price_std = current_price * volatility_estimate
                    band_p10 = predicted_price - 1.28 * price_std
                    band_p50 = predicted_price
                    band_p90 = predicted_price + 1.28 * price_std
                
                band_width_norm = (band_p90 - band_p10) / current_price
                
                predictions[horizon] = {
                    'probability_up': prob_up,
                    'direction_pred': dir_pred,
                    'confidence': confidence,
                    'expected_return': expected_return,
                    'predicted_price': predicted_price,
                    'band_p10': band_p10,
                    'band_p50': band_p50,
                    'band_p90': band_p90,
                    'band_width_norm': band_width_norm,
                    'horizon_days': int(horizon[1:]) if horizon.startswith('h') else 10
                }
                
            except Exception as e:
                logger.error(f"Error generating prediction for {symbol} {horizon}: {e}")
                predictions[horizon] = None
        
        # Calculate regime from recent data - get fresh data
        df_recent = load_cached_data(symbol, self.config['data']['interval'])
        
        if df_recent is None or len(df_recent) < 20:
            # Fallback regime if insufficient data
            regime = {'vol': 'med', 'trend': 'chop', 'r2': 0.0}
        else:
            recent_prices = df_recent['close'].tail(20)
            returns = recent_prices.pct_change().dropna()
            
            # Calculate ATR percentage 
            high_low = df_recent['high'] - df_recent['low']
            high_close = abs(df_recent['high'] - df_recent['close'].shift(1))
            low_close = abs(df_recent['low'] - df_recent['close'].shift(1))
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            atr_pct = true_range.tail(14).mean() / current_price
        
            # Linear regression for trend
            x = np.arange(len(recent_prices))
            slope, intercept = np.polyfit(x, recent_prices, 1)
            r2 = np.corrcoef(x, recent_prices)[0, 1] ** 2
            
            regime = {
                'vol': 'high' if atr_pct > 0.03 else ('low' if atr_pct < 0.015 else 'med'),
                'trend': 'up' if slope > 0 and r2 > 0.3 else ('down' if slope < 0 and r2 > 0.3 else 'chop'),
                'r2': float(r2)
            }
        
        predictions['regime'] = regime
        predictions['band_width_norm_h10'] = predictions.get('h10', {}).get('band_width_norm', 0.05)
        
        return predictions
    
    def _prepare_model_data_for_decision(self, predictions: Dict, metrics: Dict, current_price: float) -> Dict[str, Any]:
        """Prepare model data in format expected by decision engine."""
        
        # Validate inputs to prevent NoneType errors
        if not predictions:
            logger.warning("Empty predictions dict, using fallback model data")
            predictions = {}
        if not metrics:
            logger.warning("Empty metrics dict, using fallback metrics")  
            metrics = {}
            
        # Extract h10 predictions (main horizon for decision making) with safety
        h10_pred = predictions.get('h10', {}) or {}
        regime_data = predictions.get('regime', {}) or {}
        
        # Get probability and confidence safely
        prob_up = h10_pred.get('probability_up', 0.5)
        confidence = h10_pred.get('confidence', 0.0)
        expected_return = h10_pred.get('expected_return', 0.0)
        
        # Prepare data for decision engine with all ML context
        model_data = {
            'close': current_price,
            'p_up_h10': prob_up,
            'tcn_ret_h10': expected_return,  # Use actual expected return 
            'slope_ret_h10': expected_return * 0.8,  # Correlated estimate
            'bandw_norm_h10': h10_pred.get('band_width_norm', 1.0),
            'atr_pct_14': regime_data.get('vol_numeric', 0.025),
            'lr_slope_50': 0.0,  # Will be calculated from regime
            'lr_r2_50': regime_data.get('r2', 0.0),
            'mae_model_h10': metrics.get('mae_h10', 0.025),
            'mae_flat_h10': metrics.get('baseline_mae_flat_h10', 0.030), 
            'mae_slope_h10': metrics.get('baseline_mae_slope_h10', 0.032),
            'coverage_h10': metrics.get('coverage_h10', 0.8),
            'mu_up': 0.02,  # Typical upward move
            'mu_dn': -0.015,  # Typical downward move
            'earn_in_days': None,  # Not available in current data
            # Add context for LLM
            'ml_confidence': confidence,
            'ml_signal_strength': abs(prob_up - 0.5) * 2.0,  # 0-1 scale
            'gap_open_pct': 0.0,  # Not available in current data
            'atr_q33': 0.020,  # Typical volatility quantiles
            'atr_q66': 0.035
        }
        
        # Extract regime info
        regime = predictions.get('regime', {})
        if regime.get('vol') == 'high':
            model_data['atr_pct_14'] = 0.035
        elif regime.get('vol') == 'low':
            model_data['atr_pct_14'] = 0.015
        else:
            model_data['atr_pct_14'] = 0.025
            
        # Set slope from regime trend
        if regime.get('trend') == 'up':
            model_data['lr_slope_50'] = 0.5
        elif regime.get('trend') == 'down':
            model_data['lr_slope_50'] = -0.5
        else:
            model_data['lr_slope_50'] = 0.0
            
        return model_data
    
    def get_available_symbols(self) -> List[str]:
        """Get list of all configured symbols (including those without models)."""
        return self.config['data']['symbols']
    
    def health_check(self) -> Dict[str, Any]:
        """Health check for the prediction service."""
        return {
            'status': 'healthy',
            'loaded_symbols': len(self.models),
            'available_symbols': list(self.models.keys()),
            'config_interval': self.config['data']['interval'],
            'api_key_set': bool(self.api_key and self.api_key != 'demo'),
            'timestamp': datetime.now(timezone.utc).isoformat()
        }

# Global instance for Streamlit
_prediction_service = None

def get_prediction_service() -> RealTimePredictionService:
    """Get singleton prediction service instance."""
    global _prediction_service
    if _prediction_service is None:
        _prediction_service = RealTimePredictionService()
    return _prediction_service