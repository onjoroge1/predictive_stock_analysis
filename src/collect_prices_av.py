import os, time, io, json, sys, hashlib, pathlib, datetime as dt
from dateutil.relativedelta import relativedelta
import requests
import pandas as pd
import yaml
from tenacity import retry, wait_exponential, stop_after_attempt

AV_URL = "https://www.alphavantage.co/query"
API_KEY = os.getenv("ALPHAVANTAGE_API_KEY")

# ----------------- helpers -----------------
def load_config(path="config/settings.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def ensure_dir(p: pathlib.Path):
    p.mkdir(parents=True, exist_ok=True)

def parquet_path(root: pathlib.Path, symbol: str, interval: str) -> pathlib.Path:
    return root / f"{symbol.upper()}_{interval}.parquet"

def rate_limit_sleep(calls_this_minute, per_min=5):
    # AV free tier ~5 calls/min. Space calls to avoid 429s.
    if calls_this_minute >= per_min:
        time_to_sleep = 60.0
        print(f"[rate-limit] sleeping {time_to_sleep:.0f}s...")
        time.sleep(time_to_sleep)
        return 0
    return calls_this_minute

def df_from_av_json(js: dict) -> pd.DataFrame:
    # TIME_SERIES_DAILY_ADJUSTED payload key
    key = next((k for k in js.keys() if "Time Series" in k), None)
    if not key:
        raise ValueError(f"Unexpected AV payload keys: {list(js.keys())[:3]}")
    # dict of date->bars
    recs = []
    for d, row in js[key].items():
        recs.append({
            "date": pd.to_datetime(d),
            "open": float(row["1. open"]),
            "high": float(row["2. high"]),
            "low":  float(row["3. low"]),
            "close":float(row["4. close"]),
            "volume": float(row["6. volume"]) if "6. volume" in row else float(row.get("5. volume", 0))
        })
    df = pd.DataFrame(recs).sort_values("date").reset_index(drop=True)
    return df

def clamp_to_years(df: pd.DataFrame, years: int) -> pd.DataFrame:
    cutoff = pd.Timestamp.today(tz="America/New_York").normalize() - relativedelta(years=years)
    return df[df["date"] >= cutoff.tz_localize(None)].reset_index(drop=True)

def upsert_parquet(path: pathlib.Path, df_new: pd.DataFrame):
    if path.exists():
        df_old = pd.read_parquet(path)
        df = pd.concat([df_old, df_new], ignore_index=True)
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    else:
        df = df_new.copy()
    df.to_parquet(path, index=False)
    return df

# ----------------- Alpha Vantage calls -----------------
@retry(wait=wait_exponential(multiplier=1, min=4, max=60), stop=stop_after_attempt(4))
def av_call(params: dict) -> dict:
    r = requests.get(AV_URL, params=params, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    js = r.json()
    if "Note" in js:
        # hard rate limit note
        raise RuntimeError(f"AV Rate Limit: {js['Note'][:120]}")
    if "Error Message" in js:
        raise RuntimeError(js["Error Message"])
    return js

def fetch_daily_full(symbol: str) -> pd.DataFrame:
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "full",   # full history; we'll clamp to N years
        "datatype": "json",
        "apikey": API_KEY,
    }
    js = av_call(params)
    return df_from_av_json(js)

def fetch_daily_compact(symbol: str) -> pd.DataFrame:
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "compact",  # last ~100 bars for daily update
        "datatype": "json",
        "apikey": API_KEY,
    }
    js = av_call(params)
    return df_from_av_json(js)

# ----------------- main flows -----------------
def backfill_two_years(symbols, raw_dir: pathlib.Path, years=2, per_min=5):
    calls = 0
    for sym in symbols:
        calls = rate_limit_sleep(calls, per_min)
        print(f"[backfill] {sym} ...")
        df = fetch_daily_full(sym)
        df = clamp_to_years(df, years)
        out = parquet_path(raw_dir, sym, "1day")
        ensure_dir(out.parent)
        df = upsert_parquet(out, df)
        print(f"  wrote {len(df)} rows to {out}")
        calls += 1

def daily_incremental_update(symbols, raw_dir: pathlib.Path, per_min=5):
    calls = 0
    for sym in symbols:
        calls = rate_limit_sleep(calls, per_min)
        p = parquet_path(raw_dir, sym, "1day")
        if not p.exists():
            print(f"[update] {sym}: no local parquet—doing backfill instead")
            df = fetch_daily_full(sym)
        else:
            print(f"[update] {sym} compact fetch ...")
            df = fetch_daily_compact(sym)
        out = parquet_path(raw_dir, sym, "1day")
        ensure_dir(out.parent)
        df = upsert_parquet(out, df)
        print(f"  upserted {len(df)} rows for {sym}")
        calls += 1

def detect_new_symbols(cfg_symbols, raw_dir: pathlib.Path):
    existing = set([f.stem.split("_")[0] for f in raw_dir.glob("*_1day.parquet")])
    cfg = set([s.upper() for s in cfg_symbols])
    new_syms = sorted(list(cfg - existing))
    return new_syms

def main():
    if not API_KEY:
        print("ERROR: ALPHAVANTAGE_API_KEY not set"); sys.exit(1)

    cfg = load_config()
    symbols = [s.upper() for s in cfg["data"]["symbols"]]
    years = int(cfg["data"].get("years", 2))
    raw_dir = pathlib.Path(cfg["paths"]["data_raw"])
    ensure_dir(raw_dir)

    mode = (sys.argv[1] if len(sys.argv) > 1 else "daily").lower()
    if mode == "backfill":
        backfill_two_years(symbols, raw_dir, years=years, per_min=5)
    elif mode == "daily":
        daily_incremental_update(symbols, raw_dir, per_min=5)
    elif mode == "onboard":
        # detect newly added symbols in config and backfill them
        new_syms = detect_new_symbols(symbols, raw_dir)
        if not new_syms:
            print("No new symbols to onboard.")
        else:
            print(f"New symbols: {new_syms}")
            backfill_two_years(new_syms, raw_dir, years=years, per_min=5)
    else:
        print("Usage: python -m src.collect_prices_av [backfill|daily|onboard]")
        sys.exit(2)

if __name__ == "__main__":
    main()
