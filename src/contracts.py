from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

SCHEMA_DECISION = "decision_bundle.v1"

@dataclass
class Horizon:
    # return-space numbers
    pred_ret: float
    p10_ret: Optional[float] = None
    p50_ret: Optional[float] = None
    p90_ret: Optional[float] = None
    p_up: Optional[float] = None      # calibrated prob (0..1)
    bandw_norm: Optional[float] = None

@dataclass
class ModelHealth:
    mae_model: Optional[float] = None
    mae_flat: Optional[float] = None
    mae_slope: Optional[float] = None
    coverage: Optional[float] = None
    brier: Optional[float] = None

@dataclass
class RegimeInfo:
    vol: str        # "low"|"med"|"high"
    trend: str      # "up"|"down"|"chop"
    r2: Optional[float] = None
    atr_pct_14: Optional[float] = None

@dataclass
class LLMTradeJSON:
    schema: str
    symbol: str
    asof: str
    horizon_days: int
    direction: str            # "LONG"|"SHORT"|"PASS"
    confidence: float
    entry_window: dict
    stop: dict
    take_profit: dict
    min_rr: float
    rationales: List[str]
    risk_flags: List[str]
    supporting_news_ids: List[str]

@dataclass
class Decision:
    decision: str            # "NO-TRADE"|"LONG"|"SHORT"
    size: float
    stop_pct: float
    tp_pct: float
    final_score: Optional[float] = None
    reason: Optional[str] = None

@dataclass
class DecisionBundle:
    schema: str
    asof: str
    symbol: str
    interval: str                    # "1day"
    price_close: float
    horizons: Dict[str, Horizon]     # {"5":Horizon, "10":..., "20":...}
    health: Dict[str, ModelHealth]   # per horizon
    regime: RegimeInfo
    llm: Optional[LLMTradeJSON]
    decision: Decision

    def validate_or_fix(self):
        # Fill safe defaults to avoid Streamlit Nones
        for h, hz in self.horizons.items():
            if hz.p50_ret is None: hz.p50_ret = hz.pred_ret
            if hz.bandw_norm is None: hz.bandw_norm = 1.0
        return self

def to_dict(b: DecisionBundle) -> dict:
    return asdict(b)