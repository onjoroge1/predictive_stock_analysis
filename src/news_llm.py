"""
LLM-powered news analysis for trade recommendations.
"""

import json
import os
import logging
from dataclasses import dataclass
from typing import Literal
from openai import OpenAI

logger = logging.getLogger(__name__)

@dataclass
class LLMTrade:
    symbol: str
    horizon_days: int
    direction: Literal["LONG", "SHORT", "PASS"]
    confidence: float
    entry_days_within: int
    stop_pct: float
    tp_pct: float
    min_rr: float
    rationales: list
    risk_flags: list
    news_ids: list

# System prompt for LLM trade analyst
SYSTEM = """You are an equity analyst generating TRADE PROPOSALS on daily bars.
- Output STRICT JSON only matching schema llm_trade.v1; no prose.
- Use only information available at or before the provided market close date.
- If evidence is weak or mixed, return direction "PASS".
- Stops/TPs must imply >= 1.5 risk:reward unless evidence is exceptional.
"""

# User prompt template
USER_TMPL = """AS OF: {asof}
SYMBOL: {symbol}
PRICE: {price:.2f}
VOL/REGIME: atr_pct_14={atr_pct:.3f}, regime={regime}
MODEL CONTEXT:
  p_up_h10={p_up:.3f} (calibrated)
  y_ens_ret_h10={y_ens:+.4f}
  band_width_norm_h10={bandw_norm:.2f}x 1y median
  baselines: mae_flat_10={mae_flat:.4f}, mae_model_10={mae_model:.4f}
EVENTS:
  earnings_in_days={earn_in_days}, gap_open={gap_open_pct:+.2f}%
NEWS (<= close):
{news_lines}
TASK:
Return JSON exactly:
{{
 "schema":"llm_trade.v1",
 "symbol":"{symbol}",
 "asof":"{asof}",
 "horizon_days":10,
 "direction":"LONG|SHORT|PASS",
 "confidence":0.0,
 "entry_window":{{"days_within":1}},
 "stop":{{"type":"percent","value":0.02}},
 "take_profit":{{"type":"percent","value":0.04}},
 "min_rr":1.5,
 "rationales":["..."],
 "risk_flags":[],
 "supporting_news_ids":[]
}}"""

def _format_news(news_items):
    """Format news items for LLM prompt."""
    lines = []
    for it in news_items[:12]:  # cap prompt length
        tags_str = ', '.join(it.get('tags', []))
        line = f"- [id:{it['id']}] {it['src']}: \"{it['headline']}\" ({tags_str})"
        if it.get('sentiment'):
            line += f" [sentiment: {it['sentiment']:.2f}]"
        lines.append(line)
    return "\n".join(lines) if lines else "- (no headlines)"

def call_llm(symbol, asof, price_ctx, model_ctx, regime_ctx, news_items):
    """Call LLM to analyze news and generate trade recommendation."""
    # Initialize OpenAI client
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        logger.error("OPENAI_API_KEY not found")
        return _default_pass_response(symbol, asof)
    
    client = OpenAI(api_key=api_key)
    
    try:
        # Format prompt
        user = USER_TMPL.format(
            asof=asof, symbol=symbol, price=price_ctx["close"],
            atr_pct=regime_ctx["atr_pct_14"], regime=json.dumps(regime_ctx["regime"]),
            p_up=model_ctx["p_up_h10"], y_ens=model_ctx["y_ens_ret_h10"],
            bandw_norm=model_ctx["bandw_norm_h10"], mae_flat=model_ctx["mae_flat_h10"],
            mae_model=model_ctx["mae_model_h10"], earn_in_days=price_ctx.get("earn_in_days", "N/A"),
            gap_open_pct=price_ctx.get("gap_open_pct", 0.0), 
            news_lines=_format_news(news_items)
        )
        
        # Call OpenAI API using gpt-5 (the newest OpenAI model is "gpt-5" which was released August 7, 2025. do not change this unless explicitly requested by the user)
        response = client.chat.completions.create(
            model="gpt-5",
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}
            ],
            response_format={"type": "json_object"}
        )
        
        # Parse response
        txt = response.choices[0].message.content
        data = json.loads(txt)
        
        # Validate schema
        if data.get("schema") != "llm_trade.v1":
            logger.error(f"Invalid schema: {data.get('schema')}")
            return _default_pass_response(symbol, asof)
        
        # Save raw LLM output for audit
        _save_llm_log(data, symbol, asof)
        
        logger.info(f"LLM analysis for {symbol}: {data['direction']} (conf: {data['confidence']})")
        return data
        
    except Exception as e:
        logger.error(f"LLM call failed for {symbol}: {e}")
        return _default_pass_response(symbol, asof)

def _default_pass_response(symbol, asof):
    """Return default PASS response on errors."""
    return {
        "schema": "llm_trade.v1",
        "symbol": symbol,
        "asof": asof,
        "horizon_days": 10,
        "direction": "PASS",
        "confidence": 0.0,
        "entry_window": {"days_within": 1},
        "stop": {"type": "percent", "value": 0.02},
        "take_profit": {"type": "percent", "value": 0.04},
        "min_rr": 1.5,
        "rationales": ["Error in LLM analysis, defaulting to PASS"],
        "risk_flags": ["llm_error"],
        "supporting_news_ids": []
    }

def _save_llm_log(data, symbol, asof):
    """Save LLM response for audit trail."""
    try:
        import pathlib
        log_path = pathlib.Path(f"artifacts/news_logs/{symbol}_{asof}.json")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        with log_path.open('w') as f:
            json.dump(data, f, indent=2)
            
    except Exception as e:
        logger.error(f"Failed to save LLM log: {e}")

if __name__ == "__main__":
    # Example usage
    print("LLM News Analyzer ready")