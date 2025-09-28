import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
import pickle
import os
import logging
from typing import Tuple, Dict, Optional

logger = logging.getLogger(__name__)

class LGBMDirectionModel:
    """LightGBM model for directional prediction."""
    
    def __init__(self, config: dict):
        self.config = config
        self.models = {}  # Store models for each horizon
        self.calibrators = {}  # Store probability calibrators
        self.feature_names = None
        
    def prepare_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LightGBM training."""
        # Handle missing values
        X_clean = X.fillna(X.mean())
        y_clean = y.dropna()
        
        # Align X and y
        common_index = X_clean.index.intersection(y_clean.index)
        X_aligned = X_clean.loc[common_index]
        y_aligned = y_clean.loc[common_index]
        
        self.feature_names = X_aligned.columns.tolist()
        
        return X_aligned.values, y_aligned.values
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series, 
                   X_valid: pd.DataFrame, y_valid: pd.Series, 
                   horizon: str) -> lgb.Booster:
        """Train LightGBM model for specific horizon."""
        
        # Prepare data
        X_train_arr, y_train_arr = self.prepare_data(X_train, y_train)
        X_valid_arr, y_valid_arr = self.prepare_data(X_valid, y_valid)
        
        # Calculate class weights for balanced training
        unique_classes, class_counts = np.unique(y_train_arr, return_counts=True)
        total_samples = len(y_train_arr)
        # Convert to list format for LightGBM
        class_weight_list = []
        for cls in [0, 1]:  # Binary classification
            if cls in unique_classes:
                idx = np.where(unique_classes == cls)[0][0]
                weight = total_samples / (2 * class_counts[idx])
                class_weight_list.append(weight)
            else:
                class_weight_list.append(1.0)
        
        # Prepare datasets
        train_data = lgb.Dataset(X_train_arr, label=y_train_arr)
        valid_data = lgb.Dataset(X_valid_arr, label=y_valid_arr, reference=train_data)
        
        # Parameters
        params = {
            'objective': 'binary',
            'metric': ['binary_logloss', 'auc'],
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': self.config.get('learning_rate', 0.03),
            'feature_fraction': 0.9,
            'bagging_fraction': self.config.get('subsample', 0.8),
            'bagging_freq': 5,
            'min_child_samples': 20,
            'class_weight': class_weight_list,
            'verbose': -1,
            'random_state': 42
        }
        
        if self.config.get('max_depth', -1) > 0:
            params['max_depth'] = self.config['max_depth']
        
        # Train model
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, valid_data],
            valid_names=['train', 'valid'],
            num_boost_round=self.config.get('n_estimators', 600),
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=0)  # Suppress output
            ]
        )
        
        # Store model
        self.models[horizon] = model
        
        # Calculate metrics
        y_pred_prob = model.predict(X_valid_arr, num_iteration=model.best_iteration)
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        metrics = {
            'accuracy': accuracy_score(y_valid_arr, y_pred),
            'precision': precision_score(y_valid_arr, y_pred, zero_division=0),
            'recall': recall_score(y_valid_arr, y_pred, zero_division=0),
            'f1': f1_score(y_valid_arr, y_pred, zero_division=0),
            'auc': roc_auc_score(y_valid_arr, y_pred_prob)
        }
        
        logger.info(f"LGBM {horizon} - Accuracy: {metrics['accuracy']:.4f}, "
                   f"Precision: {metrics['precision']:.4f}, "
                   f"Recall: {metrics['recall']:.4f}, "
                   f"F1: {metrics['f1']:.4f}, "
                   f"AUC: {metrics['auc']:.4f}")
        
        return model
    
    def calibrate_probabilities(self, X_calib: pd.DataFrame, y_calib: pd.Series, 
                              horizon: str, method: str = 'isotonic'):
        """Calibrate model probabilities."""
        
        if horizon not in self.models:
            logger.error(f"Model for horizon {horizon} not found")
            return
        
        # Prepare data
        X_calib_arr, y_calib_arr = self.prepare_data(X_calib, y_calib)
        
        # Get uncalibrated predictions
        uncalibrated_probs = self.models[horizon].predict(
            X_calib_arr, num_iteration=self.models[horizon].best_iteration
        ).reshape(-1, 1)
        
        # Create and fit calibrator
        from sklearn.linear_model import LogisticRegression
        from sklearn.isotonic import IsotonicRegression
        
        if method == 'isotonic':
            calibrator = IsotonicRegression(out_of_bounds='clip')
        else:  # platt
            calibrator = LogisticRegression()
        
        calibrator.fit(uncalibrated_probs.ravel(), y_calib_arr)
        self.calibrators[horizon] = calibrator
        
        # Evaluate calibration
        calibrated_probs = calibrator.predict(uncalibrated_probs.ravel())
        
        logger.info(f"Calibrated probabilities for horizon {horizon} using {method}")
    
    def predict_proba(self, X, horizon: str) -> np.ndarray:
        """Predict probabilities for given horizon."""
        
        if horizon not in self.models:
            logger.error(f"Model for horizon {horizon} not found")
            return np.array([])
        
        # Prepare data - handle both DataFrame and numpy array
        if isinstance(X, pd.DataFrame):
            X_clean = X.fillna(X.mean())
            if self.feature_names:
                X_clean = X_clean[self.feature_names]
            X_values = X_clean.values
        else:
            # Already a numpy array (scaled)
            X_values = X
        
        # Get model predictions
        raw_probs = self.models[horizon].predict(
            X_values, 
            num_iteration=self.models[horizon].best_iteration
        )
        
        # Apply calibration if available
        if horizon in self.calibrators:
            calibrated_probs = self.calibrators[horizon].predict(raw_probs)
            return calibrated_probs
        
        return raw_probs
    
    def predict(self, X, horizon: str, threshold: float = 0.5) -> np.ndarray:
        """Predict binary classifications."""
        probs = self.predict_proba(X, horizon)
        return (probs > threshold).astype(int)
    
    def get_feature_importance(self, horizon: str, importance_type: str = 'gain') -> pd.DataFrame:
        """Get feature importance for specific horizon."""
        
        if horizon not in self.models:
            logger.error(f"Model for horizon {horizon} not found")
            return pd.DataFrame()
        
        model = self.models[horizon]
        importance = model.feature_importance(importance_type=importance_type)
        
        feature_imp_df = pd.DataFrame({
            'feature': self.feature_names or [f'feature_{i}' for i in range(len(importance))],
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_imp_df
    
    def save_model(self, horizon: str, filepath: str):
        """Save model for specific horizon."""
        
        if horizon not in self.models:
            logger.error(f"Model for horizon {horizon} not found")
            return
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save LightGBM model
        self.models[horizon].save_model(filepath)
        
        # Save calibrator if exists
        if horizon in self.calibrators:
            calibrator_path = str(filepath).replace('.txt', '_calibrator.pkl')
            with open(calibrator_path, 'wb') as f:
                pickle.dump(self.calibrators[horizon], f)
        
        # Save metadata
        metadata = {
            'feature_names': self.feature_names,
            'config': self.config
        }
        metadata_path = str(filepath).replace('.txt', '_metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Saved LGBM model for horizon {horizon} to {filepath}")
    
    def load_model(self, horizon: str, filepath: str):
        """Load model for specific horizon."""
        
        try:
            # Load LightGBM model
            model = lgb.Booster(model_file=filepath)
            self.models[horizon] = model
            
            # Load calibrator if exists
            calibrator_path = str(filepath).replace('.txt', '_calibrator.pkl')
            if os.path.exists(calibrator_path):
                with open(calibrator_path, 'rb') as f:
                    self.calibrators[horizon] = pickle.load(f)
            
            # Load metadata
            metadata_path = str(filepath).replace('.txt', '_metadata.pkl')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                    self.feature_names = metadata.get('feature_names')
                    if not hasattr(self, 'config') or not self.config:
                        self.config = metadata.get('config', {})
            
            logger.info(f"Loaded LGBM model for horizon {horizon} from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading model for horizon {horizon}: {e}")

def train_lgbm_models(X_train: pd.DataFrame, y_train_dict: Dict[str, pd.Series],
                     X_valid: pd.DataFrame, y_valid_dict: Dict[str, pd.Series],
                     X_calib: pd.DataFrame, y_calib_dict: Dict[str, pd.Series],
                     config: dict, save_dir: str = "models/checkpoints") -> LGBMDirectionModel:
    """Train LightGBM models for all horizons."""
    
    model = LGBMDirectionModel(config)
    
    # Train models for each horizon
    for horizon in y_train_dict.keys():
        if horizon.startswith('y_cls_h'):
            horizon_name = horizon.replace('y_cls_h', 'h')
            
            logger.info(f"Training LGBM model for horizon {horizon_name}")
            
            # Train model
            model.train_model(
                X_train, y_train_dict[horizon],
                X_valid, y_valid_dict[horizon],
                horizon_name
            )
            
            # Calibrate probabilities
            if horizon in y_calib_dict:
                model.calibrate_probabilities(
                    X_calib, y_calib_dict[horizon],
                    horizon_name, method='isotonic'
                )
            
            # Save model
            model_path = os.path.join(save_dir, f"lgbm_{horizon_name}.txt")
            model.save_model(horizon_name, model_path)
    
    return model
