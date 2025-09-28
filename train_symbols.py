#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_symbols.py
End-to-end trainer for per-symbol LightGBM direction models with
isotonic calibration and split-conformal return bands.

Artifacts per symbol (in models/checkpoints):
  - lgbm_{SYM}_h{5,10,20}.txt
  - {SYM}_h{5,10,20}_calibrator.pkl
  - {SYM}_h{5,10,20}_conformal.pkl
  - feature_scaler_{SYM}.pkl
  - feature_manifest_{SYM}.json
  - {SYM}_bundle.json  (meta: feature_set_id, features_hash, train window, versions)

Usage:
  python train_symbols.py --symbols AAPL,MSFT,UBER,GOOGL,TSLA --interval 1day --bars 1500 --refresh
"""

from __future__ import annotations
import argparse
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import joblib

# LightGBM
try:
    from lightgbm import LGBMClassifier
except Exception as e:
    raise RuntimeError("LightGBM is required. pip install lightgbm") from e

# Project imports
try:
    from src.features import build_features, FEATURES, FEATURE_SET_ID
except Exception as e:
    raise RuntimeError("Missing src/features.py with build_features, FEATURES, FEATURE_SET_ID") from e

# Optional: data refresh
def _maybe_sync_symbol(symbol: str, interval: str, bars: int, api_key: str | None):
    """
    If src.data_ingest.sync_symbol is present, refresh data; otherwise we expect cached parquet.
    """
    try:
        from src.data_ingest import sync_symbol
        df = sync_symbol(symbol, interval, bars, api_key)  # should cache to data/raw/{SYM}_{interval}.parquet
        return df
    except Exception:
        return None  # non-fatal; we will load cached parquet


# ----------------------------
# Label generation (return space)
# ----------------------------
def make_future_returns(df: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    """
    Compute log-returns over future horizons on 'close'.
    Returns a DataFrame with columns: ret_h5, ret_h10, ret_h20 (log returns).
    """
    if "close" not in df.columns:
        raise ValueError("Input price DataFrame must contain 'close' column.")
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    for h in horizons:
        out[f"ret_h{h}"] = np.log(close.shift(-h) / close)
    return out


def make_direction_labels(ret_df: pd.DataFrame, horizons: List[int]) -> pd.DataFrame:
    """
    Convert future return labels into binary direction (1 if up > 0, else 0).
    """
    lab = pd.DataFrame(index=ret_df.index)
    for h in horizons:
        r = ret_df[f"ret_h{h}"]
        lab[f"dir_h{h}"] = (r > 0).astype(int)
    return lab


# ----------------------------
# Conformal wrapper (return space)
# ----------------------------
@dataclass
class SplitConformalReturn:
    """
    Simple split-conformal predictor that stores return-space quantiles
    from validation residuals. For each horizon we store three quantiles
    (p10/p50/p90) of predicted return distribution centered on model's
    expected return proxy (here: calibrated probability → isotonic p→r mapping optional).
    In this minimal form, we infer quantiles from residuals around the median (0).
    """
    quantiles: Dict[str, float]  # keys: ret_p10, ret_p50, ret_p90
    alpha: float = 0.1
    residuals: List[float] = None  # optional diagnostics

    def ret_quantiles(self, p_up: float | None = None) -> Tuple[float, float, float]:
        return (
            float(self.quantiles["ret_p10"]),
            float(self.quantiles["ret_p50"]),
            float(self.quantiles["ret_p90"]),
        )


def fit_split_conformal_returns(y_true: np.ndarray, y_pred_ret: np.ndarray, alpha: float = 0.1) -> SplitConformalReturn:
    """
    Fit split-conformal intervals in return space using residuals on a validation split.
    y_true, y_pred_ret are arrays of realized and predicted RETURNS (log-returns).

    We compute symmetric quantiles around the median of residuals as a robust heuristic.
    """
    resid = y_true - y_pred_ret
    # residual quantiles
    qlo = np.quantile(resid[~np.isnan(resid)], alpha)
    qhi = np.quantile(resid[~np.isnan(resid)], 1 - alpha)
    # For median predictor (0), conformal bands around 0:
    ret_p10 = qlo
    ret_p50 = 0.0
    ret_p90 = qhi
    return SplitConformalReturn(
        quantiles={"ret_p10": float(ret_p10), "ret_p50": float(ret_p50), "ret_p90": float(ret_p90)},
        alpha=alpha,
        residuals=resid.tolist()
    )


# ----------------------------
# Utilities
# ----------------------------
def features_hash(features: List[str]) -> str:
    return hashlib.sha256(json.dumps(features).encode()).hexdigest()[:12]


def train_val_split_idx(n_rows: int, val_frac: float = 0.2) -> Tuple[np.ndarray, np.ndarray]:
    val_size = max(64, int(n_rows * val_frac))
    train_idx = np.arange(0, n_rows - val_size)
    val_idx = np.arange(n_rows - val_size, n_rows)
    return train_idx, val_idx


def ensure_dirs():
    Path("models/checkpoints").mkdir(parents=True, exist_ok=True)
    Path("data/raw").mkdir(parents=True, exist_ok=True)


def save_json(path: Path, obj: dict):
    path.write_text(json.dumps(obj, indent=2))


def load_prices(symbol: str, interval: str) -> pd.DataFrame:
    p = Path("data/raw") / f"{symbol}_{interval}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Missing cached parquet for {symbol} at {p}")
    df = pd.read_parquet(p)
    # normalize index
    if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df["timestamp"], utc=False)).drop(columns=["timestamp"], errors="ignore")
    df = df.sort_index()
    return df


# ----------------------------
# Trainer (per symbol)
# ----------------------------
def train_symbol(
    symbol: str,
    interval: str = "1day",
    bars: int = 1500,
    refresh: bool = False,
    api_key: str | None = None,
    horizons: Tuple[int, int, int] = (5, 10, 20),
    random_state: int = 123,
) -> dict:
    """
    Train per-horizon direction models + isotonic calibrators + conformal return bands, save artifacts.
    Returns metadata for bundle.
    """
    ensure_dirs()

    # 0) Optional refresh
    if refresh:
        _maybe_sync_symbol(symbol, interval, bars, api_key)

    # 1) Load prices
    prices = load_prices(symbol, interval)
    if prices.empty or "close" not in prices.columns:
        raise RuntimeError(f"{symbol}: invalid price data")

    # 2) Build features (must match serving pipeline!)
    feats = build_features(prices)  # DataFrame with columns == FEATURES
    if list(feats.columns) != list(FEATURES):
        raise RuntimeError(f"{symbol}: build_features mismatch.\nExpected {FEATURES}\nGot {list(feats.columns)}")

    # 3) Labels in return space & directions
    ret_df = make_future_returns(prices, list(horizons))
    dir_df = make_direction_labels(ret_df, list(horizons))

    # 4) Align & drop NaNs caused by lookahead
    df_all = pd.concat([feats, ret_df, dir_df], axis=1)
    
    # Fill NaN features with forward fill, then backward fill, then 0
    df_all[FEATURES] = df_all[FEATURES].ffill().bfill().fillna(0)
    
    # Only drop rows where labels are NaN (due to lookahead)
    label_cols = [f"ret_h{h}" for h in horizons] + [f"dir_h{h}" for h in horizons]
    df_all = df_all.dropna(subset=label_cols)

    if len(df_all) < 200:
        raise RuntimeError(f"{symbol}: not enough rows after feature/label join ({len(df_all)})")

    X = df_all[FEATURES].astype(float)
    # save split indices
    train_idx, val_idx = train_val_split_idx(len(X), val_frac=0.2)
    Xtr, Xva = X.iloc[train_idx], X.iloc[val_idx]

    # 5) Fit scaler *on training slice only*
    scaler = StandardScaler()
    scaler.fit(Xtr)
    Xtr_s = pd.DataFrame(scaler.transform(Xtr), index=Xtr.index, columns=Xtr.columns)
    Xva_s = pd.DataFrame(scaler.transform(Xva), index=Xva.index, columns=Xva.columns)

    # 6) Train per-horizon LGBM + isotonic calibration + conformal (return space)
    ck = Path("models/checkpoints")
    out_meta = {
        "symbol": symbol,
        "interval": interval,
        "feature_set_id": FEATURE_SET_ID,
        "features": FEATURES,
        "features_hash": features_hash(FEATURES),
        "train_start": str(Xtr.index.min()),
        "train_end": str(Xtr.index.max()),
        "val_start": str(Xva.index.min()),
        "val_end": str(Xva.index.max()),
        "models": {}
    }

    for h in horizons:
        y_dir_tr = df_all.loc[Xtr.index, f"dir_h{h}"].astype(int).values
        y_dir_va = df_all.loc[Xva.index, f"dir_h{h}"].astype(int).values
        # Direction model
        clf = LGBMClassifier(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=-1,
        )
        clf.fit(Xtr_s, y_dir_tr, eval_set=[(Xva_s, y_dir_va)], callbacks=[])
        # Calibrator (isotonic)
        p_up_va_raw = clf.predict_proba(Xva_s)[:, 1]
        calib = IsotonicRegression(out_of_bounds="clip")
        calib.fit(p_up_va_raw, y_dir_va)
        p_up_va_cal = calib.predict(p_up_va_raw)
        try:
            auc = roc_auc_score(y_dir_va, p_up_va_cal)
        except Exception:
            auc = float("nan")

        # Return-space conformal: baseline expected return proxy = 0 (median),
        # residuals based on realized returns at horizon (OOT on val)
        y_ret_va = df_all.loc[Xva.index, f"ret_h{h}"].astype(float).values
        y_pred_ret_va = np.zeros_like(y_ret_va)  # median return proxy 0; can be upgraded later with p2r mapping
        conf = fit_split_conformal_returns(y_true=y_ret_va, y_pred_ret=y_pred_ret_va, alpha=0.1)

        # Save artifacts
        clf.booster_.save_model(str(ck / f"lgbm_{symbol}_h{h}.txt"))
        joblib.dump(calib, ck / f"{symbol}_h{h}_calibrator.pkl")
        
        # Save conformal as JSON (robust, no class path issues)
        conf_json = {"ret_p10": conf.quantiles["ret_p10"], "ret_p50": conf.quantiles["ret_p50"], 
                     "ret_p90": conf.quantiles["ret_p90"], "alpha": conf.alpha}
        (ck / f"{symbol}_h{h}_conformal.json").write_text(json.dumps(conf_json, indent=2))

        out_meta["models"][f"h{h}"] = {"val_auc": float(auc), "n_train": int(len(Xtr_s)), "n_val": int(len(Xva_s))}

    # 7) Save scaler and manifest + bundle meta
    joblib.dump(scaler, ck / f"feature_scaler_{symbol}.pkl")
    save_json(ck / f"feature_manifest_{symbol}.json", {
        "feature_set_id": FEATURE_SET_ID,
        "features": FEATURES,
        "features_hash": features_hash(FEATURES)
    })
    save_json(ck / f"{symbol}_bundle.json", out_meta)

    return out_meta


# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Train per-symbol LightGBM + calibration + conformal bands.")
    ap.add_argument("--symbols", type=str, required=True,
                    help="Comma-separated symbols, e.g., AAPL,MSFT,UBER,GOOGL,TSLA")
    ap.add_argument("--interval", type=str, default="1day")
    ap.add_argument("--bars", type=int, default=1500)
    ap.add_argument("--refresh", action="store_true", help="Refresh price cache before training")
    ap.add_argument("--api_key", type=str, default=None, help="Provider API key if refresh is enabled")
    return ap.parse_args()


def main():
    args = parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    print(f"[train] symbols={symbols} interval={args.interval} bars={args.bars} refresh={args.refresh}")

    successes, failures = [], []
    for sym in symbols:
        try:
            meta = train_symbol(
                symbol=sym,
                interval=args.interval,
                bars=args.bars,
                refresh=args.refresh,
                api_key=args.api_key,
            )
            print(f"[ok] {sym}: models saved. AUCs: " +
                  ", ".join(f"{h}:{meta['models'][h]['val_auc']:.3f}" for h in sorted(meta["models"].keys())))
            successes.append(sym)
        except Exception as e:
            print(f"[fail] {sym}: {e}")
            failures.append((sym, str(e)))

    print("\n========== SUMMARY ==========")
    if successes:
        print("Trained:", ", ".join(successes))
    if failures:
        print("Failed:")
        for sym, err in failures:
            print(f"  - {sym}: {err}")

    # Exit code
    import sys
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
