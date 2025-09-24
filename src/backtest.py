import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, roc_auc_score
try:
    from .features import FeatureEngine, build_sequences
    from .labels import make_labels, validate_labels
    from .models_lgbm import LGBMDirectionModel
    from .models_tcn import TCNModel
    from .conformal import MultiQuantileConformalPredictor, evaluate_coverage
except ImportError:
    from features import FeatureEngine, build_sequences
    from labels import make_labels, validate_labels
    from models_lgbm import LGBMDirectionModel
    from models_tcn import TCNModel
    from conformal import MultiQuantileConformalPredictor, evaluate_coverage

logger = logging.getLogger(__name__)

class WalkForwardBacktester:
    """Walk-forward backtesting with proper time-series validation."""
    
    def __init__(self, config: dict):
        self.config = config
        self.fold_length = config['backtest']['fold_length_bars']
        self.refit_every = config['backtest']['refit_every_bars']
        self.min_train_bars = config['backtest']['min_train_bars']
        self.horizons = config['labels']['horizons']
        
        # Initialize models
        self.lgbm_model = LGBMDirectionModel(config['model']['lgbm'])
        self.tcn_model = TCNModel(config['model']['tcn'])
        self.conformal_predictors = {}
        
        # Results storage
        self.results = []
        self.metrics_history = []
        
    def prepare_fold_data(self, df: pd.DataFrame, features_df: pd.DataFrame, 
                         labels_df: pd.DataFrame, train_start: int, train_end: int,
                         valid_start: int, valid_end: int, test_start: int, test_end: int) -> Dict:
        """Prepare data for a single fold."""
        
        # Time-based splits to avoid leakage
        train_idx = df.index[train_start:train_end]
        valid_idx = df.index[valid_start:valid_end]
        test_idx = df.index[test_start:test_end]
        
        # Features
        X_train = features_df.loc[train_idx].dropna()
        X_valid = features_df.loc[valid_idx].dropna()
        X_test = features_df.loc[test_idx].dropna()
        
        # Labels - separate regression and classification
        y_train_reg = {}
        y_train_cls = {}
        y_valid_reg = {}
        y_valid_cls = {}
        y_test_reg = {}
        y_test_cls = {}
        
        for h in self.horizons:
            reg_col = f'y_reg_h{h}'
            cls_col = f'y_cls_h{h}'
            
            if reg_col in labels_df.columns:
                y_train_reg[reg_col] = labels_df.loc[train_idx, reg_col].dropna()
                y_valid_reg[reg_col] = labels_df.loc[valid_idx, reg_col].dropna()
                y_test_reg[reg_col] = labels_df.loc[test_idx, reg_col].dropna()
            
            if cls_col in labels_df.columns:
                y_train_cls[cls_col] = labels_df.loc[train_idx, cls_col].dropna()
                y_valid_cls[cls_col] = labels_df.loc[valid_idx, cls_col].dropna()
                y_test_cls[cls_col] = labels_df.loc[test_idx, cls_col].dropna()
        
        # Align features and labels
        common_train_idx = X_train.index.intersection(
            set.intersection(*[y_train_reg[col].index for col in y_train_reg.keys()] +
                           [y_train_cls[col].index for col in y_train_cls.keys()])
        )
        
        common_valid_idx = X_valid.index.intersection(
            set.intersection(*[y_valid_reg[col].index for col in y_valid_reg.keys()] +
                           [y_valid_cls[col].index for col in y_valid_cls.keys()])
        )
        
        common_test_idx = X_test.index.intersection(
            set.intersection(*[y_test_reg[col].index for col in y_test_reg.keys()] +
                           [y_test_cls[col].index for col in y_test_cls.keys()])
        )
        
        # Final aligned data
        fold_data = {
            'X_train': X_train.loc[common_train_idx],
            'X_valid': X_valid.loc[common_valid_idx],
            'X_test': X_test.loc[common_test_idx],
            'y_train_reg': {col: y_train_reg[col].loc[common_train_idx] for col in y_train_reg.keys()},
            'y_valid_reg': {col: y_valid_reg[col].loc[common_valid_idx] for col in y_valid_reg.keys()},
            'y_test_reg': {col: y_test_reg[col].loc[common_test_idx] for col in y_test_reg.keys()},
            'y_train_cls': {col: y_train_cls[col].loc[common_train_idx] for col in y_train_cls.keys()},
            'y_valid_cls': {col: y_valid_cls[col].loc[common_valid_idx] for col in y_valid_cls.keys()},
            'y_test_cls': {col: y_test_cls[col].loc[common_test_idx] for col in y_test_cls.keys()},
        }
        
        return fold_data
    
    def train_models_fold(self, fold_data: Dict):
        """Train models for a single fold."""
        
        # Fit feature scaler
        feature_engine = FeatureEngine(self.config['features'])
        feature_engine.fit_scaler(fold_data['X_train'])
        
        # Scale features
        X_train_scaled = feature_engine.transform_features(fold_data['X_train'])
        X_valid_scaled = feature_engine.transform_features(fold_data['X_valid'])
        
        # Train LightGBM models
        for h in self.horizons:
            cls_col = f'y_cls_h{h}'
            if cls_col in fold_data['y_train_cls']:
                horizon_name = f'h{h}'
                self.lgbm_model.train_model(
                    X_train_scaled, fold_data['y_train_cls'][cls_col],
                    X_valid_scaled, fold_data['y_valid_cls'][cls_col],
                    horizon_name
                )
        
        # Prepare sequences for TCN
        X_train_seq, y_train_seq = build_sequences(
            X_train_scaled, 
            pd.DataFrame(fold_data['y_train_reg']),
            window=self.config['features']['window']
        )
        
        X_valid_seq, y_valid_seq = build_sequences(
            X_valid_scaled,
            pd.DataFrame(fold_data['y_valid_reg']),
            window=self.config['features']['window']
        )
        
        # Train TCN models
        for h in self.horizons:
            reg_col = f'y_reg_h{h}'
            if reg_col in y_train_seq and len(y_train_seq[reg_col]) > 0:
                horizon_name = f'h{h}'
                self.tcn_model.train_model(
                    X_train_seq, y_train_seq[reg_col],
                    X_valid_seq, y_valid_seq[reg_col],
                    horizon_name
                )
        
        return feature_engine
    
    def evaluate_fold(self, fold_data: Dict, feature_engine: FeatureEngine) -> Dict:
        """Evaluate models on test set for a single fold."""
        
        # Scale test features
        X_test_scaled = feature_engine.transform_features(fold_data['X_test'])
        
        # Prepare test sequences
        X_test_seq, y_test_seq = build_sequences(
            X_test_scaled,
            pd.DataFrame(fold_data['y_test_reg']),
            window=self.config['features']['window']
        )
        
        fold_metrics = {}
        
        for h in self.horizons:
            horizon_name = f'h{h}'
            reg_col = f'y_reg_h{h}'
            cls_col = f'y_cls_h{h}'
            
            horizon_metrics = {'horizon': h}
            
            # Regression predictions (TCN)
            if reg_col in fold_data['y_test_reg'] and horizon_name in self.tcn_model.models:
                y_true_reg = fold_data['y_test_reg'][reg_col].values
                
                if len(X_test_seq) > 0:
                    y_pred_reg = self.tcn_model.predict(X_test_seq, horizon_name)
                    
                    # Align predictions with true values (accounting for sequence window)
                    if len(y_pred_reg) == len(y_true_reg):
                        # Regression metrics
                        mae = mean_absolute_error(y_true_reg, y_pred_reg)
                        rmse = np.sqrt(mean_squared_error(y_true_reg, y_pred_reg))
                        
                        horizon_metrics.update({
                            'mae': mae,
                            'rmse': rmse,
                            'mean_abs_return': np.mean(np.abs(y_true_reg))
                        })
                        
                        # Directional accuracy
                        direction_true = (y_true_reg > 0).astype(int)
                        direction_pred = (y_pred_reg > 0).astype(int)
                        direction_acc = accuracy_score(direction_true, direction_pred)
                        horizon_metrics['direction_accuracy'] = direction_acc
            
            # Classification predictions (LightGBM)
            if cls_col in fold_data['y_test_cls'] and horizon_name in self.lgbm_model.models:
                y_true_cls = fold_data['y_test_cls'][cls_col].values
                
                # Align features with labels
                common_idx = X_test_scaled.index.intersection(fold_data['y_test_cls'][cls_col].index)
                if len(common_idx) > 0:
                    X_test_aligned = X_test_scaled.loc[common_idx]
                    y_true_cls_aligned = fold_data['y_test_cls'][cls_col].loc[common_idx].values
                    
                    y_pred_prob = self.lgbm_model.predict_proba(X_test_aligned, horizon_name)
                    y_pred_cls = self.lgbm_model.predict(X_test_aligned, horizon_name)
                    
                    if len(y_pred_cls) == len(y_true_cls_aligned):
                        # Classification metrics
                        cls_acc = accuracy_score(y_true_cls_aligned, y_pred_cls)
                        
                        try:
                            auc = roc_auc_score(y_true_cls_aligned, y_pred_prob)
                        except:
                            auc = 0.5  # Default for edge cases
                        
                        horizon_metrics.update({
                            'classification_accuracy': cls_acc,
                            'auc': auc,
                            'class_balance': np.mean(y_true_cls_aligned)
                        })
            
            fold_metrics[horizon_name] = horizon_metrics
        
        return fold_metrics
    
    def run_backtest(self, df: pd.DataFrame, market_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Run complete walk-forward backtest."""
        
        logger.info("Starting walk-forward backtest")
        
        # Build features
        feature_engine = FeatureEngine(self.config['features'])
        features_df = feature_engine.build_features(df, market_df)
        
        # Build labels
        labels_df = make_labels(df, self.horizons, self.config['labels']['target'])
        
        # Validate no leakage
        if not validate_labels(labels_df, features_df):
            logger.error("Label validation failed - potential data leakage detected")
            return pd.DataFrame()
        
        # Align data
        common_idx = features_df.index.intersection(labels_df.index)
        features_df = features_df.loc[common_idx]
        labels_df = labels_df.loc[common_idx]
        df_aligned = df.loc[common_idx]
        
        total_bars = len(df_aligned)
        
        if total_bars < self.min_train_bars + self.fold_length:
            logger.error(f"Insufficient data: {total_bars} bars, need at least {self.min_train_bars + self.fold_length}")
            return pd.DataFrame()
        
        # Walk-forward loop
        fold_num = 0
        start_idx = 0
        
        while start_idx + self.min_train_bars + self.fold_length < total_bars:
            fold_num += 1
            
            # Define fold boundaries
            train_start = start_idx
            train_end = start_idx + self.min_train_bars
            valid_start = train_end
            valid_end = valid_start + self.fold_length // 2
            test_start = valid_end
            test_end = min(test_start + self.fold_length, total_bars)
            
            logger.info(f"Fold {fold_num}: Train[{train_start}:{train_end}], "
                       f"Valid[{valid_start}:{valid_end}], Test[{test_start}:{test_end}]")
            
            # Prepare fold data
            fold_data = self.prepare_fold_data(
                df_aligned, features_df, labels_df,
                train_start, train_end, valid_start, valid_end, test_start, test_end
            )
            
            # Check if we have enough data
            if len(fold_data['X_train']) < 100 or len(fold_data['X_test']) < 10:
                logger.warning(f"Insufficient data in fold {fold_num}, skipping")
                start_idx += self.refit_every
                continue
            
            # Train models
            try:
                feature_engine_fold = self.train_models_fold(fold_data)
                
                # Evaluate fold
                fold_metrics = self.evaluate_fold(fold_data, feature_engine_fold)
                
                # Store results
                fold_result = {
                    'fold': fold_num,
                    'train_start': df_aligned.index[train_start],
                    'train_end': df_aligned.index[train_end-1],
                    'test_start': df_aligned.index[test_start],
                    'test_end': df_aligned.index[test_end-1],
                    'train_samples': len(fold_data['X_train']),
                    'test_samples': len(fold_data['X_test'])
                }
                fold_result.update(fold_metrics)
                
                self.results.append(fold_result)
                
                logger.info(f"Fold {fold_num} completed successfully")
                
            except Exception as e:
                logger.error(f"Error in fold {fold_num}: {e}")
            
            # Move to next fold
            start_idx += self.refit_every
        
        # Convert results to DataFrame
        if self.results:
            results_df = pd.DataFrame(self.results)
            logger.info(f"Backtest completed: {len(self.results)} folds")
            return results_df
        else:
            logger.error("No successful folds in backtest")
            return pd.DataFrame()
    
    def get_summary_metrics(self, results_df: pd.DataFrame) -> Dict:
        """Calculate summary metrics across all folds."""
        
        if results_df.empty:
            return {}
        
        summary = {}
        
        for h in self.horizons:
            horizon_name = f'h{h}'
            
            # Extract metrics for this horizon
            horizon_data = []
            for _, row in results_df.iterrows():
                if horizon_name in row and isinstance(row[horizon_name], dict):
                    horizon_data.append(row[horizon_name])
            
            if not horizon_data:
                continue
            
            horizon_summary = {}
            
            # Aggregate metrics
            for metric in ['mae', 'rmse', 'direction_accuracy', 'classification_accuracy', 'auc']:
                values = [d.get(metric) for d in horizon_data if d.get(metric) is not None]
                if values:
                    horizon_summary[f'{metric}_mean'] = np.mean(values)
                    horizon_summary[f'{metric}_std'] = np.std(values)
                    horizon_summary[f'{metric}_median'] = np.median(values)
            
            summary[f'horizon_{h}'] = horizon_summary
        
        return summary

def run_backtest(symbol: str, config: dict, market_data: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict]:
    """Run backtest for a single symbol."""
    
    from .data_ingest import load_cached_data
    
    # Load data
    df = load_cached_data(symbol, config['data']['interval'])
    
    if df is None or df.empty:
        logger.error(f"No data available for {symbol}")
        return pd.DataFrame(), {}
    
    # Initialize backtester
    backtester = WalkForwardBacktester(config)
    
    # Run backtest
    results_df = backtester.run_backtest(df, market_data)
    
    # Get summary metrics
    summary = backtester.get_summary_metrics(results_df)
    
    return results_df, summary
