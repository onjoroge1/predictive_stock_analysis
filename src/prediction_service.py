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
import lightgbm as lgb
import math

def _safe_num(x, default=None):
    """Safely convert value to float, returning default if conversion fails."""
    try:
        return float(x)
    except:
        return default

def safe_get(d, key, default=None):
    """Safely get value from dictionary, returning default if key not found or d is None."""
    return d[key] if isinstance(d, dict) and key in d else default

def _arith_from_logret(r_log: float) -> float:
    """Convert log-return to arithmetic return (e.g., 0.01 -> ~1.005...)."""
    try:
        return math.expm1(float(r_log))
    except Exception:
        return 0.0

def _price_from_logret(price_now: float, r_log: float) -> float:
    """Convert log-return to price prediction."""
    try:
        return float(price_now) * math.exp(float(r_log))
    except Exception:
        return float(price_now)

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
# DecisionEngine removed - using standalone decide.py module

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
        # DecisionEngine removed - using standalone decide.py module
        
        # API key - use environment configuration
        from env_config import get_api_key
        self.api_key = get_api_key('TWELVE_DATA_API_KEY')
        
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
                manifest_path = f"models/checkpoints/feature_manifest_{symbol}.json"
                if os.path.exists(manifest_path):
                    import json
                    with open(manifest_path, 'r') as f:
                        manifest = json.load(f)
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
    
    def _load_lgb(self, path: str):
        """Load LightGBM model with consistent probability function."""
        import lightgbm as lgb
        import numpy as np
        
        booster = lgb.Booster(model_file=str(path))
        
        # Always return class-1 prob; shape is (n,)
        def predict_proba(X):
            p1 = booster.predict(np.asarray(X), raw_score=False)
            if p1.ndim == 1:  # binary case
                return np.column_stack([1.0 - p1, p1])
            return p1
            
        return booster, predict_proba
    
    def _load_symbol_models(self, symbol: str) -> Optional[Dict]:
        """Load trained models for a specific symbol."""
        
        # Construct absolute paths relative to workspace root
        script_dir = os.path.dirname(os.path.abspath(__file__))
        workspace_root = os.path.dirname(script_dir)
        
        # Load feature scaler (new format)
        scaler_path = os.path.join(workspace_root, "models", "checkpoints", f"feature_scaler_{symbol}.pkl")
        if not os.path.exists(scaler_path):
            logger.warning(f"No scaler found for {symbol} at {scaler_path}")
            return None
            
        import joblib
        scaler = joblib.load(scaler_path)
        
        # Load LightGBM models and conformal predictors
        lgbm_model = LGBMDirectionModel(self.config.get('model', {}).get('lgbm', {}))
        lgbm_model.models = {}  # Initialize models dict
        lgbm_regression_models = {}  # New: regression models
        conformal_predictors = {}
        horizons = self.config['labels']['horizons']
        loaded_horizons = []
        
        for h in horizons:
            horizon_name = f'h{h}'
            model_path = os.path.join(workspace_root, "models", "checkpoints", f"lgbm_{symbol}_{horizon_name}.txt")
            reg_model_path = os.path.join(workspace_root, "models", "checkpoints", f"lgbm_reg_{symbol}_{horizon_name}.txt")
            conformal_path = os.path.join(workspace_root, "models", "checkpoints", f"{symbol}_{horizon_name}_conformal.json")
            calibrator_path = os.path.join(workspace_root, "models", "checkpoints", f"{symbol}_{horizon_name}_calibrator.pkl")
            
            if os.path.exists(model_path):
                # Use consistent LightGBM native loader
                booster, proba_fn = self._load_lgb(model_path)
                lgbm_model.models[horizon_name] = booster
                lgbm_model.proba_functions = getattr(lgbm_model, 'proba_functions', {})
                lgbm_model.proba_functions[horizon_name] = proba_fn
                loaded_horizons.append(horizon_name)
                
                # Load calibrator if available
                if os.path.exists(calibrator_path):
                    import joblib
                    calibrator = joblib.load(calibrator_path)
                    if 'calibrator' not in lgbm_model.models:
                        lgbm_model.models['calibrator'] = {}
                    lgbm_model.models['calibrator'][horizon_name] = calibrator
                
                # Load regression model if available
                if os.path.exists(reg_model_path):
                    try:
                        reg_booster = lgb.Booster(model_file=str(reg_model_path))
                        lgbm_regression_models[horizon_name] = reg_booster
                        logger.info(f"Loaded regression model for {symbol} {horizon_name}")
                    except Exception as e:
                        logger.warning(f"Failed to load regression model for {symbol} {horizon_name}: {e}")
                
                # Load conformal predictor if available (JSON format)
                if os.path.exists(conformal_path):
                    try:
                        with open(conformal_path, 'r') as f:
                            conf_data = json.load(f)
                        
                        def get_ret_quantiles():
                            return conf_data["ret_p10"], conf_data["ret_p50"], conf_data["ret_p90"]
                        
                        conformal_predictors[horizon_name] = get_ret_quantiles
                        logger.info(f"Loaded conformal predictor for {symbol} {horizon_name}")
                    except Exception as e:
                        logger.warning(f"Failed to load conformal predictor for {symbol} {horizon_name}: {e}")
        
        if not loaded_horizons:
            return None
            
        return {
            'scaler': scaler,
            'lgbm': lgbm_model,
            'lgbm_regression': lgbm_regression_models,  # New: regression models
            'conformal': conformal_predictors,
            'calibrator': getattr(lgbm_model, 'models', {}).get('calibrator', {}),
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
            current_price = _safe_num(df_recent['close'].iloc[-1], 0.0)
            current_time = df_recent.index[-1]
            
            # Defensive check for current_price
            if current_price <= 0:
                logger.error(f"Invalid current_price for {symbol}: {current_price}")
                return {
                    "symbol": symbol,
                    "timestamp": current_time,
                    "error": "invalid_price",
                    "trading_decision": {"decision": "NO-TRADE", "reason": "invalid_price"}
                }
            
            # Build features using standardized function (same as training)
            from features import build_features, FEATURES, check_feature_alignment
            features_df = build_features(df_recent)
            
            # Defensive check for features
            if features_df is None or features_df.empty:
                logger.error(f"Failed to build features for {symbol}")
                return {
                    "symbol": symbol,
                    "timestamp": current_time,
                    "error": "no_features",
                    "trading_decision": {"decision": "NO-TRADE", "reason": "no_features"}
                }
            
            # Feature alignment check - hard fail if mismatch
            script_dir = os.path.dirname(os.path.abspath(__file__))
            workspace_root = os.path.dirname(script_dir)
            manifest_path = os.path.join(workspace_root, "models", "checkpoints", f"feature_manifest_{symbol}.json")
            if os.path.exists(manifest_path):
                with open(manifest_path, 'r') as f:
                    manifest = json.load(f)
                expected_features = manifest.get("features", FEATURES)
                
                # Strict validation: exact column match required
                actual_cols = list(features_df.columns)
                if actual_cols != expected_features:
                    logger.error(f"Feature mismatch for {symbol}: expected {len(expected_features)} cols, got {len(actual_cols)}")
                    logger.error(f"Expected: {expected_features[:5]}...")
                    logger.error(f"Actual: {actual_cols[:5]}...")
                    return {
                        "symbol": symbol,
                        "timestamp": current_time,
                        "error": f"feature_mismatch: expected {len(expected_features)} cols, got {len(actual_cols)}",
                        "trading_decision": {"decision": "NO-TRADE", "reason": "feature_mismatch"}
                    }
            
            # IMPORTANT: pass UN-SCALED latest row; _generate_predictions will scale exactly once
            latest_features = features_df.tail(1)
            
            if latest_features.empty:
                logger.error(f"No recent features available for {symbol}")
                return None
            
            # Compute a real ATR% from OHLC for confidence (not a standardized z-score)
            df_recent = df.tail(60).copy()
            tr = pd.concat(
                [
                    (df_recent["high"] - df_recent["low"]),
                    (df_recent["high"] - df_recent["close"].shift(1)).abs(),
                    (df_recent["low"] - df_recent["close"].shift(1)).abs(),
                ],
                axis=1,
            ).max(axis=1)
            atr14 = float(tr.rolling(14, min_periods=5).mean().iloc[-1]) if len(tr) else 0.0
            atr_pct_14 = (atr14 / float(current_price)) if current_price else 0.0
            
            # Generate predictions
            predictions = self._generate_predictions(symbol, latest_features, current_price, atr_pct_14=atr_pct_14)
            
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
            # Simple trading decision based on predictions
            try:
                # Use h10 horizon for decision making
                horizon = 'h10'
                if horizon in predictions:
                    pred = predictions[horizon]
                    prob_up = pred.get('probability_up', 0.5)
                    confidence = pred.get('confidence', 0.0)
                    
                    # Simple decision logic
                    if prob_up >= 0.62 and confidence >= 0.35:
                        decision = "BUY"
                        size = min((prob_up - 0.5) * 2 * 0.1, 0.1)  # Kelly-lite sizing
                    elif prob_up <= 0.38 and confidence >= 0.35:
                        decision = "SELL"
                        size = min((0.5 - prob_up) * 2 * 0.1, 0.1)
                    else:
                        decision = "PASS"
                        size = 0.0
                else:
                    decision = "PASS"
                    size = 0.0
                
                trading_decision = {
                    "decision": {
                        "decision": decision,
                        "size": size,
                        "reason": "model_signal" if decision != "PASS" else "insufficient_signal",
                        "confidence": confidence if 'confidence' in locals() else 0.0
                    },
                    "context": {
                        "llm": {
                            "schema": "ai_trade.v1",
                            "action": decision,
                            "entry_price": current_price,
                            "confidence": confidence if 'confidence' in locals() else 0.0,
                            "uncertainty": "MEDIUM",
                            "rationales": [f"Model prediction: {prob_up:.3f} up probability"]
                        }
                    }
                }
                
                logger.info(f"Generated trading decision for {symbol}: {decision}")
                
            except Exception as e:
                logger.error(f"Trading decision failed for {symbol}: {e}")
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
                            "confidence": 0.0,
                            "uncertainty": "HIGH",
                            "rationales": [f"System error: {str(e)[:100]}"]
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
    
    def _generate_predictions(
        self,
        symbol: str,
        features: pd.DataFrame,
        current_price: float,
        atr_pct_14: float | None = None,
    ) -> Dict[str, Any]:
        """Generate predictions for all horizons with defensive guards."""
        
        predictions = {}
        models = safe_get(self.models, symbol)
        
        if models is None:
            logger.error(f"No models available for {symbol}")
            return {}
        
        # --- FEATURE GUARDS ---
        if features is None or features.empty:
            logger.error(f"Empty or None features for {symbol}")
            return {}
        
        # Clean features
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().bfill()
        features = features.iloc[-1:]  # latest row only
        if features.isnull().any(axis=1).iloc[0]:
            logger.error(f"NaN in latest features for {symbol}")
            return {}
        
        # Ensure current_price is a float
        current_price = _safe_num(current_price, 0.0)
        if current_price <= 0:
            logger.error(f"Invalid current_price for {symbol}: {current_price}")
            return {}
        
        # Check scaler availability
        scaler = models.get('scaler')
        if scaler is None:
            logger.error(f"Missing scaler for {symbol}")
            return {}
        
        try:
            X_scaled = scaler.transform(features)  # preserves 1xN
        except Exception as e:
            logger.error(f"Scaler transform failed for {symbol}: {e}")
            return {}
        
        for horizon in safe_get(models, 'horizons', []):
            try:
                # Defensive check for model availability
                lgbm_model = safe_get(models, 'lgbm')
                if lgbm_model is None:
                    logger.warning(f"No LightGBM model for {symbol} {horizon}")
                    predictions[horizon] = None
                    continue
                
                # Get LightGBM predictions with error handling
                try:
                    prob = lgbm_model.predict_proba(X_scaled, horizon)
                    direction = lgbm_model.predict(X_scaled, horizon)
                except Exception as e:
                    logger.error(f"LightGBM prediction failed for {symbol} {horizon}: {e}")
                    predictions[horizon] = None
                    continue
                
                # --- PROBABILITY (with calibrator) ---
                # Robust probability extraction - LightGBM convention is [p_down, p_up]
                if hasattr(prob, "ndim") and prob.ndim == 2 and prob.shape[1] >= 2:
                    p_up_raw = float(prob[0, 1])  # [p_down, p_up] - column 1 = p_up
                elif hasattr(prob, "__len__") and len(prob) >= 2:
                    p_up_raw = float(prob[1])  # last element = p_up
                else:
                    # single score → convert to probability with logistic if needed
                    p = float(prob if not hasattr(prob, "__len__") else prob[0])
                    p_up_raw = 1.0 / (1.0 + np.exp(-p))  # logistic as last resort

                # Apply isotonic calibration if available
                calib = models.get('calibrator', {}).get(horizon)
                if calib is not None:
                    try:
                        p_up = float(np.clip(calib.transform([p_up_raw])[0], 0.0, 1.0))
                    except Exception:
                        p_up = float(np.clip(p_up_raw, 0.0, 1.0))
                else:
                    p_up = float(np.clip(p_up_raw, 0.0, 1.0))

                # Ensure we never have exactly 0 or 1 (for numerical stability)
                p_up = max(1e-6, min(1 - 1e-6, p_up))
                p_down = 1.0 - p_up
                
                # Direction prediction
                dir_pred = int(_safe_num(direction[0] if len(direction) > 0 else 0, 0))
                
                # --- EXPECTED RETURN FROM REGRESSION MODEL (LOG-RETURN SPACE) ---
                # Use regression model for actual return prediction
                regression_models = models.get('lgbm_regression', {})
                regression_model = regression_models.get(horizon)
                
                # Get regression prediction in log-return space
                mu_log = 0.0  # Default log-return
                if regression_model:
                    try:
                        # Get regression prediction (log return) - use scaled inputs
                        reg_prediction = regression_model.predict(X_scaled)
                        mu_log = float(reg_prediction[0])  # First (and only) prediction
                        logger.debug(f"Regression log-return prediction for {symbol} {horizon}: {mu_log:.6f}")
                    except Exception as e:
                        logger.warning(f"Regression prediction failed for {symbol} {horizon}: {e}")
                        # Fallback to probability-based estimation
                        hist_scale = 0.006  # ~0.6% default
                        mu_log = np.log(1.0 + (p_up - 0.5) * 2.0 * hist_scale)  # Convert to log space
                else:
                    # Fallback: map confidence to an empirical daily scale in log space
                    hist_scale = 0.006  # ~0.6% default
                    mu_log = np.log(1.0 + (p_up - 0.5) * 2.0 * hist_scale)  # Convert to log space
                
                # Convert log-return to arithmetic return for display
                expected_return = _arith_from_logret(mu_log)
                predicted_price = _price_from_logret(current_price, mu_log)
                
                # --- CONFIDENCE ---
                # Use the real ATR% passed from caller (computed from OHLC), not standardized features
                atr_pct = atr_pct_14 if atr_pct_14 is not None else 0.025  # Default 2.5% ATR

                # Confidence calculation will be done after band calculation to use arithmetic return values
                
                # Initialize default values
                ret_p10, ret_p50, ret_p90 = 0.0, 0.0, 0.0
                band_p10, band_p50, band_p90 = predicted_price, predicted_price, predicted_price
                
                # Generate uncertainty bands using regression + conformal residuals (LOG-RETURN SPACE)
                conformal_predictor = models.get('conformal', {}).get(horizon)
                if conformal_predictor and regression_model:
                    try:
                        # Get conformal quantiles (residual-based in log-return space)
                        if callable(conformal_predictor):
                            resid_q10, resid_q50, resid_q90 = conformal_predictor()
                            q10_log = mu_log + resid_q10
                            q50_log = mu_log + resid_q50
                            q90_log = mu_log + resid_q90
                        else:
                            # Handle different conformal JSON schemas explicitly
                            if all(k in conformal_predictor for k in ("resid_p10", "resid_p50", "resid_p90")):
                                # residual quantiles in LOG space
                                q10_log = mu_log + float(conformal_predictor["resid_p10"])
                                q50_log = mu_log + float(conformal_predictor["resid_p50"])
                                q90_log = mu_log + float(conformal_predictor["resid_p90"])
                            elif all(k in conformal_predictor for k in ("ret_log_p10", "ret_log_p50", "ret_log_p90")):
                                # final quantiles provided in LOG space
                                q10_log = float(conformal_predictor["ret_log_p10"])
                                q50_log = float(conformal_predictor["ret_log_p50"])
                                q90_log = float(conformal_predictor["ret_log_p90"])
                            elif all(k in conformal_predictor for k in ("ret_p10", "ret_p50", "ret_p90")):
                                # final quantiles provided in ARITHMETIC space
                                q10_log = math.log1p(float(conformal_predictor["ret_p10"]))
                                q50_log = math.log1p(float(conformal_predictor["ret_p50"]))
                                q90_log = math.log1p(float(conformal_predictor["ret_p90"]))
                            else:
                                # unknown schema -> use the point estimate only
                                q10_log = q50_log = q90_log = mu_log
                        
                        # Enforce ordering in log-space
                        if q10_log > q50_log: q10_log, q50_log = q50_log, q10_log
                        if q50_log > q90_log: q50_log, q90_log = q90_log, q50_log
                        if q10_log > q50_log: q10_log, q50_log = q50_log, q10_log  # re-check
                        
                        # Convert log-return quantiles to arithmetic space
                        ret_p10 = _arith_from_logret(q10_log)
                        ret_p50 = _arith_from_logret(q50_log)
                        ret_p90 = _arith_from_logret(q90_log)
                        
                        # Calculate price bands
                        band_p10 = _price_from_logret(current_price, q10_log)
                        band_p50 = _price_from_logret(current_price, q50_log)
                        band_p90 = _price_from_logret(current_price, q90_log)
                        
                        logger.debug(f"Conformal bands for {symbol} {horizon}: q10_log={q10_log:.4f}, q50_log={q50_log:.4f}, q90_log={q90_log:.4f}")
                    except Exception as e:
                        logger.warning(f"Conformal band calculation failed for {symbol} {horizon}: {e}")
                        # Fallback to volatility-based estimate
                        volatility_estimate = 0.02  # 2% daily volatility estimate
                        price_std = current_price * volatility_estimate
                        ret_p10 = expected_return - 1.28 * volatility_estimate
                        ret_p50 = expected_return
                        ret_p90 = expected_return + 1.28 * volatility_estimate
                        band_p10 = predicted_price - 1.28 * price_std
                        band_p50 = predicted_price
                        band_p90 = predicted_price + 1.28 * price_std
                else:
                    # Fallback to volatility-based estimate
                    volatility_estimate = 0.02  # 2% daily volatility estimate
                    price_std = current_price * volatility_estimate
                    ret_p10 = expected_return - 1.28 * volatility_estimate
                    ret_p50 = expected_return
                    ret_p90 = expected_return + 1.28 * volatility_estimate
                    band_p10 = predicted_price - 1.28 * price_std
                    band_p50 = predicted_price
                    band_p90 = predicted_price + 1.28 * price_std
                
                # Calculate confidence using arithmetic return values
                try:
                    # Use existing confidence calculation with clean inputs
                    # Prefer local import if the module sits next to this file; fall back to src/
                    try:
                        from confidence_calculator_v2 import compute_confidence
                    except Exception:  # pragma: no cover
                        from src.confidence_calculator_v2 import compute_confidence
                    conf, conf_meta = compute_confidence(
                        p_hat=float(p_up),
                        p10=float(ret_p10) if ret_p10 is not None else None,
                        p90=float(ret_p90) if ret_p90 is not None else None,
                        close=float(current_price),
                        atr_pct_14=float(atr_pct) if atr_pct is not None else 0.025,
                        symbol=symbol,
                        horizon=horizon,
                        pred_log=None
                    )
                except Exception as e:
                    logger.warning(f"Confidence calculation failed for {symbol} {horizon}: {e}")
                    # Fallback: distance from 0.5 scaled by historical reliability
                    hist_prec = 0.55  # 0.5–0.65 typical
                    conf = abs(p_up - 0.5) * 2.0 * (0.5 + (hist_prec - 0.5)*2.0)  # ~0–1
                    conf_meta = {'fallback': True}

                # Clamp confidence to valid range
                confidence = max(0.0, min(1.0, float(conf)))
                
                # Validation guards for band ordering and value ranges
                try:
                    # Ensure band ordering: P10 ≤ P50 ≤ P90
                    if band_p10 > band_p50:
                        logger.warning(f"Band ordering issue for {symbol} {horizon}: P10 > P50, swapping")
                        band_p10, band_p50 = band_p50, band_p10
                    if band_p50 > band_p90:
                        logger.warning(f"Band ordering issue for {symbol} {horizon}: P50 > P90, swapping")
                        band_p50, band_p90 = band_p90, band_p50
                    if band_p10 > band_p90:
                        logger.warning(f"Band ordering issue for {symbol} {horizon}: P10 > P90, swapping")
                        band_p10, band_p90 = band_p90, band_p10
                    
                    # Clamp probabilities to valid range
                    p_up = max(0.001, min(0.999, p_up))
                    p_down = 1.0 - p_up
                    
                    # Clamp confidence to valid range
                    confidence = max(0.0, min(1.0, confidence))
                    
                    # Clamp expected return to reasonable range
                    expected_return = max(-0.5, min(0.5, expected_return))  # ±50% max
                    
                except Exception as e:
                    logger.warning(f"Validation failed for {symbol} {horizon}: {e}")
                
                band_width_norm = _safe_num((band_p90 - band_p10) / current_price, 0.0)
                
                predictions[horizon] = {
                    'probability_up': p_up,
                    'probability_down': p_down,
                    'direction_pred': dir_pred,
                    'confidence': confidence,
                    'expected_return': expected_return,  # arithmetic return
                    'predicted_price': predicted_price,
                    'ret_p10': ret_p10,  # arithmetic return quantiles
                    'ret_p50': ret_p50,
                    'ret_p90': ret_p90,
                    'band_p10': band_p10,  # price bands
                    'band_p50': band_p50,
                    'band_p90': band_p90,
                    'band_width_norm': band_width_norm,
                    'horizon_days': int(horizon[1:]) if horizon.startswith('h') else 10
                }
                
            except Exception as e:
                logger.error(f"Error generating prediction for {symbol} {horizon}: {e}")
                predictions[horizon] = {
                    'probability_up': 0.5,
                    'direction_pred': 0,
                    'confidence': 0.0,
                    'expected_return': 0.0,
                    'predicted_price': current_price,
                    'band_p10': current_price * 0.98,
                    'band_p50': current_price,
                    'band_p90': current_price * 1.02,
                    'band_width_norm': 0.04,
                    'horizon_days': int(horizon[1:]) if horizon.startswith('h') else 10,
                    'error': str(e)
                }
        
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
        
        # Safe access to h10 predictions
        h10_pred = predictions.get('h10')
        if h10_pred is not None:
            predictions['band_width_norm_h10'] = h10_pred.get('band_width_norm', 0.05)
        else:
            predictions['band_width_norm_h10'] = 0.05
        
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