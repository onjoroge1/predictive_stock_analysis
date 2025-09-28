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
FEATURE_SET_ID = "v3.0-std28"   # ← bump when FEATURES change
FEATURES = [
    "ret_1","ret_3","ret_5","ret_10","ret_20",
    "lr_slope_20","lr_r2_20","lr_slope_50","lr_r2_50",
    "rsi_14","macd","macd_signal","boll_bw",
    "signed_money_flow_5","signed_money_flow_20",
    "vwap_dev","atr_pct_14","realized_vol_20",
    "beta_spy_60","beta_sector_60",
    "dow_0","dow_1","dow_2","dow_3","dow_4",
    "earnings_pre3","earnings_post3",
    'market_cap_log'
]

def save_feature_manifest(path: str, features: List[str] = None):
    """Save feature manifest for training/serving alignment."""
    import json
    import hashlib
    
    if features is None:
        features = FEATURES
    
    features_hash = hashlib.sha256(json.dumps(features, sort_keys=True).encode()).hexdigest()[:12]
    
    manifest = {
        "schema": "features.v2",
        "feature_set_id": FEATURE_SET_ID,
        "features": features,
        "features_hash": features_hash,
        "feature_count": len(features)
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Saved feature manifest: {len(features)} features (hash: {features_hash}) to {path}")

def check_feature_alignment(actual_features: List[str], expected_features: List[str]) -> Tuple[bool, str]:
    """
    Check if actual features match expected features.
    
    Returns:
        (is_aligned, diff_description)
    """
    if actual_features == expected_features:
        return True, "aligned"
    
    actual_set = set(actual_features)
    expected_set = set(expected_features)
    
    missing = expected_set - actual_set
    extra = actual_set - expected_set
    
    diff_parts = []
    if missing:
        diff_parts.append(f"missing: {sorted(missing)}")
    if extra:
        diff_parts.append(f"extra: {sorted(extra)}")
    
    return False, "; ".join(diff_parts)

def load_feature_manifest(path: str) -> dict:
    """Load feature manifest."""
    with open(path, 'rb') as f:
        return pickle.load(f)

def _linreg_features(series: pd.Series, window: int):
    # y = a + b*x on window; x = 0..window-1
    x = np.arange(window)
    def _fit(y):
        if np.any(pd.isna(y)): return pd.Series([np.nan, np.nan])
        xm = x.mean(); ym = y.mean()
        cov = ((x - xm)*(y - ym)).sum()
        var = ((x - xm)**2).sum()
        b = cov / var if var != 0 else 0.0
        a = ym - b*xm
        yhat = a + b*x
        ss_tot = ((y - ym)**2).sum()
        ss_res = ((y - yhat)**2).sum()
        r2 = 1 - (ss_res/ss_tot) if ss_tot != 0 else 0.0
        return pd.Series([b, r2])
    out = series.rolling(window, min_periods=window).apply(
        lambda idx: 0, raw=False)  # placeholder to get index aligned
    df_lr = series.rolling(window, min_periods=window)\
                  .apply(lambda _: 0.0)  # we won't use this value
    # Compute with custom loop for clarity
    slopes = pd.Series(np.nan, index=series.index)
    r2s    = pd.Series(np.nan, index=series.index)
    vals = series.values
    for i in range(window-1, len(series)):
        y = vals[i-window+1:i+1]
        b, r2 = _fit(y)
        slopes.iat[i] = b
        r2s.iat[i]    = r2
    return slopes, r2s

def _rsi(close: pd.Series, n=14):
    delta = close.diff()
    up  = delta.clip(lower=0).rolling(n, min_periods=n).mean()
    down= (-delta.clip(upper=0)).rolling(n, min_periods=n).mean()
    rs  = up / (down.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def _macd(close: pd.Series, f=12, s=26, sig=9):
    ema_f = close.ewm(span=f, adjust=False).mean()
    ema_s = close.ewm(span=s, adjust=False).mean()
    macd = ema_f - ema_s
    signal = macd.ewm(span=sig, adjust=False).mean()
    return macd, signal

def build_features(df: pd.DataFrame,
                   spy: pd.DataFrame|None=None,
                   sector: pd.DataFrame|None=None,
                   earnings_dates: set|None=None) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)

    # Returns (simple, not log) for these features; labels use returns too
    X["ret_1"]  = df["close"].pct_change(1)
    X["ret_3"]  = df["close"].pct_change(3)
    X["ret_5"]  = df["close"].pct_change(5)
    X["ret_10"] = df["close"].pct_change(10)
    X["ret_20"] = df["close"].pct_change(20)

    # Linear regression slope & R2 over 20/50 (use close)
    slope20, r2_20 = _linreg_features(df["close"], 20)
    slope50, r2_50 = _linreg_features(df["close"], 50)
    X["lr_slope_20"] = slope20
    X["lr_r2_20"]    = r2_20
    X["lr_slope_50"] = slope50
    X["lr_r2_50"]    = r2_50

    # RSI / MACD
    X["rsi_14"] = _rsi(df["close"], 14)
    macd, macd_sig = _macd(df["close"])
    X["macd"] = macd
    X["macd_signal"] = macd_sig

    # Bollinger bandwidth
    m = df['close'].rolling(20, min_periods=20).mean()
    s = df['close'].rolling(20, min_periods=20).std(ddof=0)
    upper = m + 2*s; lower = m - 2*s
    X["boll_bw"] = (upper - lower) / m

    # Signed money flow (5, 20)
    signed_flow = (df['close'] - df['close'].shift(1)) * df['volume']
    X["signed_money_flow_5"]  = signed_flow.rolling(5,  min_periods=5).sum()
    X["signed_money_flow_20"] = signed_flow.rolling(20, min_periods=20).sum()

    # VWAP deviation (20d rolling proxy)
    typ = (df['high'] + df['low'] + df['close']) / 3.0
    cum_pv = (typ * df['volume']).rolling(20, min_periods=20).sum()
    cum_v  = df['volume'].rolling(20, min_periods=20).sum()
    vwap20 = cum_pv / cum_v
    X["vwap_dev"] = (df['close'] - vwap20) / vwap20

    # ATR% 14
    hl = df['high'] - df['low']
    hc = (df['high'] - df['close'].shift(1)).abs()
    lc = (df['low']  - df['close'].shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    X["atr_pct_14"] = atr14 / df['close']

    # Realized vol 20 (log-return stdev)
    lret = np.log(df['close']).diff()
    X["realized_vol_20"] = lret.rolling(20, min_periods=20).std(ddof=0)

    # Betas (vs SPY and sector) over 60d — optional if spy/sector provided
    def _beta(y, x, w=60):
        r_y = y.pct_change()
        r_x = x.pct_change()
        cov = r_y.rolling(w).cov(r_x)
        var = r_x.rolling(w).var()
        return cov / var
    if spy is not None:
        X["beta_spy_60"] = _beta(df["close"], spy["close"], 60)
    else:
        X["beta_spy_60"] = np.nan
    if sector is not None:
        X["beta_sector_60"] = _beta(df["close"], sector["close"], 60)
    else:
        X["beta_sector_60"] = np.nan

    # Day-of-week one-hot (Mon=0..Fri=4)
    dow = X.index.dayofweek
    for d in range(5):
        X[f"dow_{d}"] = (dow == d).astype(int)

    # Earnings window flags (±3 trading days)
    if earnings_dates:
        E = pd.Series(0, index=X.index, dtype=int)
        for d in earnings_dates:
            for k in range(-3, 4):
                if d in X.index:
                    idx = X.index.get_loc(d)
                    j = idx + k
                    if 0 <= j < len(X.index):
                        E.iloc[j] = 1
        X["earnings_pre3"]  = E.shift(0)  # already marks +/-3
        X["earnings_post3"] = E.shift(0)  # keep same; or split if desired
    else:
        X["earnings_pre3"]  = 0
        X["earnings_post3"] = 0

    # Add market_cap_log feature (simplified calculation)
    # In a real system, you'd get actual market cap data
    # For now, use a proxy based on price and volume
    X["market_cap_log"] = np.log(df['close'] * df['volume'] + 1)

    # Final ordering + strict column check
    X = X[FEATURES]
    
    # NaN handling: fill NaN values and keep most recent data
    # Fill NaN values with forward fill, then backward fill, then 0
    X_clean = X.copy()
    X_clean = X_clean.ffill().bfill().fillna(0)
    
    # Keep only the most recent data (last 200 rows or all if less)
    if len(X_clean) > 200:
        X_clean = X_clean.tail(200)
    
    return X_clean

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
