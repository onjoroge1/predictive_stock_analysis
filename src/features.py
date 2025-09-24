import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import pickle
import os

logger = logging.getLogger(__name__)

# STANDARDIZED FEATURES - Single source of truth for training/serving alignment
FEATURES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "lr_slope_20", "lr_r2_20", "lr_slope_50", "lr_r2_50", 
    "rsi_14", "macd", "macd_signal", "boll_bw",
    "signed_money_flow_5", "signed_money_flow_20",
    "vwap_dev", "atr_pct_14", "realized_vol_20",
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4"
]

def save_feature_manifest(path: str, features: List[str]):
    """Save feature manifest for training/serving alignment."""
    manifest = {
        "schema": "features.v1",
        "features": features,
        "feature_count": len(features)
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(manifest, f)
    logger.info(f"Saved feature manifest: {len(features)} features to {path}")

def load_feature_manifest(path: str) -> dict:
    """Load feature manifest."""
    with open(path, 'rb') as f:
        return pickle.load(f)

class FeatureEngine:
    """Feature engineering class for technical indicators and market features."""
    
    def __init__(self, config: dict):
        self.config = config
        self.window = config.get('window', 128)
        self.include_features = config.get('include', [])
        self.scaler = StandardScaler()
        self.fitted = False
        
    def calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate return features matching FEATURES list exactly."""
        features = pd.DataFrame(index=df.index)
        close = df['close']
        
        # Log returns for exact FEATURES alignment: ret_1, ret_3, ret_5, ret_10, ret_20
        for window in [1, 3, 5, 10, 20]:
            features[f'ret_{window}'] = np.log(close / close.shift(window))
            
        return features
    
    def calculate_lr_slope_r2(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate linear regression slope and R² over rolling windows."""
        features = pd.DataFrame(index=df.index)
        close = df['close']
        
        for window in [10, 20, 50]:
            slopes = []
            r2_scores = []
            
            for i in range(len(df)):
                if i < window - 1:
                    slopes.append(np.nan)
                    r2_scores.append(np.nan)
                    continue
                
                y = close.iloc[i-window+1:i+1].values
                x = np.arange(len(y)).reshape(-1, 1)
                
                if len(y) == window and not np.isnan(y).any():
                    lr = LinearRegression()
                    lr.fit(x, y)
                    
                    slope = lr.coef_[0]
                    r2 = lr.score(x, y)
                    
                    slopes.append(slope)
                    r2_scores.append(r2)
                else:
                    slopes.append(np.nan)
                    r2_scores.append(np.nan)
            
            features[f'lr_slope_{window}'] = slopes
            features[f'lr_r2_{window}'] = r2_scores
            
        return features
    
    def calculate_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate RSI (Relative Strength Index)."""
        close = df['close']
        delta = close.diff()
        
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return pd.Series(rsi, index=df.index, name='rsi')
    
    def calculate_macd(self, df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Calculate MACD indicator."""
        close = df['close']
        
        ema_fast = close.ewm(span=fast).mean()
        ema_slow = close.ewm(span=slow).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        
        features = pd.DataFrame(index=df.index)
        features['macd'] = macd_line
        features['macd_signal'] = signal_line
        features['macd_histogram'] = histogram
        
        return features
    
    def calculate_bollinger_bands(self, df: pd.DataFrame, period: int = 20, std_dev: int = 2) -> pd.DataFrame:
        """Calculate Bollinger Bands and bandwidth."""
        close = df['close']
        
        sma = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        
        bandwidth = (upper_band - lower_band) / sma
        
        features = pd.DataFrame(index=df.index)
        features['bb_upper'] = upper_band
        features['bb_middle'] = sma
        features['bb_lower'] = lower_band
        features['bb_bandwidth'] = bandwidth
        features['bb_position'] = (close - lower_band) / (upper_band - lower_band)
        
        return features
    
    def calculate_signed_money_flow(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate signed money flow features."""
        features = pd.DataFrame(index=df.index)
        
        close = df['close']
        volume = df['volume']
        
        # Price change
        price_change = close.diff()
        
        # Signed volume (positive if price up, negative if price down)
        signed_volume = volume * np.sign(price_change)
        
        # Money flow
        money_flow = price_change * volume
        
        features['signed_volume'] = signed_volume
        features['money_flow'] = money_flow
        
        # Rolling sums and means
        for window in [5, 10, 20]:
            features[f'money_flow_sum_{window}'] = money_flow.rolling(window).sum()
            features[f'signed_volume_mean_{window}'] = signed_volume.rolling(window).mean()
            
        return features
    
    def calculate_vwap_deviation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate VWAP and deviation features."""
        features = pd.DataFrame(index=df.index)
        
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        volume = df['volume']
        
        # VWAP calculation
        cum_pv = (typical_price * volume).cumsum()
        cum_vol = volume.cumsum()
        vwap = cum_pv / cum_vol
        
        # Daily VWAP (reset each day)
        df_copy = df.copy()
        if hasattr(df_copy.index, 'date'):
            df_copy['date'] = df_copy.index.date
        else:
            df_copy['date'] = pd.to_datetime(df_copy.index).date
        
        daily_vwap = df_copy.groupby('date').apply(
            lambda x: ((x['high'] + x['low'] + x['close']) / 3 * x['volume']).cumsum() / x['volume'].cumsum()
        ).reset_index(level=0, drop=True)
        
        features['vwap'] = vwap
        features['daily_vwap'] = daily_vwap
        features['vwap_deviation'] = (df['close'] - daily_vwap) / daily_vwap
        
        return features
    
    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate Average True Range and ATR percentage."""
        features = pd.DataFrame(index=df.index)
        
        high = df['high']
        low = df['low']
        close = df['close']
        prev_close = close.shift(1)
        
        tr1 = high - low
        tr2 = np.abs(high - prev_close)
        tr3 = np.abs(low - prev_close)
        
        true_range = np.maximum(tr1, np.maximum(tr2, tr3))
        atr = true_range.rolling(window=period).mean()
        
        features['atr'] = atr
        features['atr_pct'] = atr / close
        
        return features
    
    def calculate_realized_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate realized volatility over different windows."""
        features = pd.DataFrame(index=df.index)
        
        returns = np.log(df['close'] / df['close'].shift(1))
        
        for window in [10, 20, 60]:
            vol = returns.rolling(window=window).std() * np.sqrt(252 * 24 * 12)  # Annualized for 5min data
            features[f'realized_vol_{window}'] = vol
            
        return features
    
    def calculate_market_beta(self, df: pd.DataFrame, market_df: pd.DataFrame, period: int = 60) -> pd.DataFrame:
        """Calculate rolling beta to market (SPY)."""
        features = pd.DataFrame(index=df.index)
        
        if market_df.empty or df.empty:
            features['market_beta'] = np.nan
            return features
        
        # Align data
        common_index = df.index.intersection(market_df.index)
        if len(common_index) < period:
            features['market_beta'] = np.nan
            return features
        
        stock_returns = np.log(df.loc[common_index, 'close'] / df.loc[common_index, 'close'].shift(1))
        market_returns = np.log(market_df.loc[common_index, 'close'] / market_df.loc[common_index, 'close'].shift(1))
        
        betas = []
        for i in range(len(common_index)):
            if i < period - 1:
                betas.append(np.nan)
                continue
                
            stock_ret_window = stock_returns.iloc[i-period+1:i+1]
            market_ret_window = market_returns.iloc[i-period+1:i+1]
            
            if stock_ret_window.isna().any() or market_ret_window.isna().any():
                betas.append(np.nan)
                continue
                
            covariance = np.cov(stock_ret_window, market_ret_window)[0, 1]
            market_variance = np.var(market_ret_window)
            
            if market_variance > 0:
                beta = covariance / market_variance
            else:
                beta = np.nan
                
            betas.append(beta)
        
        # Map back to full index
        beta_series = pd.Series(betas, index=common_index)
        features['market_beta'] = beta_series.reindex(df.index)
        
        return features
    
    def _calculate_dow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate day-of-week features."""
        features = pd.DataFrame(index=df.index)
        
        # Get day of week (0=Monday, 4=Friday)
        dow = df.index.dayofweek
        
        # Create binary features for each trading day
        for i in range(5):  # Monday to Friday
            features[f'dow_{i}'] = (dow == i).astype(int)
        
        return features
    
    def build_features(self, df: pd.DataFrame, market_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Build standardized feature set enforcing FEATURES list."""
        if df.empty:
            return pd.DataFrame()
        
        all_features = pd.DataFrame(index=df.index)
        
        # Calculate ALL required features (ignore config filtering for production alignment)
        # Returns
        returns_feat = self.calculate_returns(df)
        all_features = pd.concat([all_features, returns_feat], axis=1)
        
        # Linear regression slopes and R²
        lr_feat = self.calculate_lr_slope_r2(df)
        all_features = pd.concat([all_features, lr_feat], axis=1)
        
        # RSI (exact FEATURES name: rsi_14)
        all_features['rsi_14'] = self.calculate_rsi(df, period=14)
        
        # MACD
        macd_feat = self.calculate_macd(df)
        all_features = pd.concat([all_features, macd_feat], axis=1)
        
        # Bollinger Bands
        bb_feat = self.calculate_bollinger_bands(df)
        all_features = pd.concat([all_features, bb_feat], axis=1)
        
        # Signed Money Flow
        smf_feat = self.calculate_signed_money_flow(df)
        all_features = pd.concat([all_features, smf_feat], axis=1)
        
        # VWAP Deviation
        vwap_feat = self.calculate_vwap_deviation(df)
        all_features = pd.concat([all_features, vwap_feat], axis=1)
        
        # ATR
        atr_feat = self.calculate_atr(df)
        all_features = pd.concat([all_features, atr_feat], axis=1)
        
        # Realized Volatility
        vol_feat = self.calculate_realized_volatility(df)
        all_features = pd.concat([all_features, vol_feat], axis=1)
        
        # Day of week features
        dow_feat = self._calculate_dow_features(df)
        all_features = pd.concat([all_features, dow_feat], axis=1)
        
        # Clean features
        all_features = all_features.replace([np.inf, -np.inf], np.nan)
        all_features = all_features.fillna(method='ffill').dropna()
        
        # ENFORCE STANDARDIZED FEATURES - only return specified columns in exact order
        try:
            standardized_features = all_features[FEATURES].copy()
            logger.info(f"Built {len(FEATURES)} standardized features for {len(standardized_features)} samples")
            return standardized_features
        except KeyError as e:
            missing_features = set(FEATURES) - set(all_features.columns)
            available_features = set(all_features.columns) & set(FEATURES)
            logger.error(f"Missing features: {missing_features}")
            logger.info(f"Available: {len(available_features)}/{len(FEATURES)} features")
            
            # Return available features only (for debugging)
            available_cols = [f for f in FEATURES if f in all_features.columns]
            logger.warning(f"Returning {len(available_cols)} available features for graceful degradation")
            return all_features[available_cols].copy()
    
    def fit_scaler(self, features_df: pd.DataFrame):
        """Fit the feature scaler on training data."""
        if features_df.empty:
            logger.warning("Cannot fit scaler on empty features")
            return
            
        # Remove any remaining NaN values for fitting
        clean_features = features_df.fillna(features_df.mean())
        
        self.scaler.fit(clean_features)
        self.fitted = True
        logger.info(f"Fitted scaler on {clean_features.shape} features")
    
    def transform_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Transform features using fitted scaler."""
        if not self.fitted:
            logger.error("Scaler not fitted. Call fit_scaler first.")
            return features_df
            
        if features_df.empty:
            return features_df
        
        # Fill NaN with mean for transformation
        clean_features = features_df.fillna(features_df.mean())
        
        # Transform
        scaled_values = self.scaler.transform(clean_features)
        scaled_df = pd.DataFrame(scaled_values, index=features_df.index, columns=features_df.columns)
        
        return scaled_df
    
    def save_scaler(self, filepath: str):
        """Save fitted scaler to file."""
        if not self.fitted:
            logger.error("Cannot save unfitted scaler")
            return
            
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.scaler, f)
        logger.info(f"Saved scaler to {filepath}")
    
    def load_scaler(self, filepath: str):
        """Load scaler from file."""
        try:
            with open(filepath, 'rb') as f:
                self.scaler = pickle.load(f)
            self.fitted = True
            logger.info(f"Loaded scaler from {filepath}")
        except FileNotFoundError:
            logger.error(f"Scaler file not found: {filepath}")
        except Exception as e:
            logger.error(f"Error loading scaler: {e}")

def build_sequences(features_df: pd.DataFrame, labels_df: pd.DataFrame, 
                   window: int = 128) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build sequences for TCN model."""
    
    if features_df.empty or labels_df.empty:
        return np.array([]), {}
    
    # Align features and labels
    common_index = features_df.index.intersection(labels_df.index)
    features_aligned = features_df.loc[common_index]
    labels_aligned = labels_df.loc[common_index]
    
    # Build sequences
    X_sequences = []
    y_sequences = {}
    
    # Initialize y_sequences for each label column
    for col in labels_aligned.columns:
        y_sequences[col] = []
    
    for i in range(window, len(features_aligned)):
        # Feature sequence
        X_seq = features_aligned.iloc[i-window:i].values
        X_sequences.append(X_seq)
        
        # Label values at current timestamp
        for col in labels_aligned.columns:
            y_sequences[col].append(labels_aligned.iloc[i][col])
    
    X_sequences = np.array(X_sequences)
    
    # Convert y_sequences to numpy arrays
    for col in y_sequences:
        y_sequences[col] = np.array(y_sequences[col])
    
    logger.info(f"Built {len(X_sequences)} sequences with window={window}")
    logger.info(f"Sequence shape: {X_sequences.shape}")
    
    return X_sequences, y_sequences
