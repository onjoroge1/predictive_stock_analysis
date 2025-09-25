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
SYSTEM = """You are an equity analyst generating DAILY swing-trade proposals on end-of-day data.

RULES
- Output STRICT JSON only. No prose, no markdown.
- Conform to the exact JSON schema provided by the user.
- Use ONLY information available at or before the given market close (no future leakage).
- If evidence is weak or contradictory, return "action":"PASS".
- Risk:reward (take_profit vs stop_loss) must be >= 1.5 unless action is PASS.
- Stops must be sane: 1.0%–5.0% from entry (or use the provided ATR bounds).
- If uncertainty is HIGH or model underperforms baselines, lean PASS unless news/fundamentals are strongly aligned.
- Prefer consistency with the model direction unless you have very strong contradictory evidence.

STYLE
- Be decisive but safe. Favor PASS when uncertain.
- Keep rationales short, factual, and attributable (models / news / fundamentals).
"""

# User prompt template
USER_TMPL = """TASK: Produce a swing-trade recommendation for the next 10 trading days.
DATE (asof): {asof}
SYMBOL: {symbol}

PRICE CONTEXT
- last_close: {price:.2f}
- gap_open_pct_today: {gap_open_pct:+.2f}
- atr_pct_14: {atr_pct:.3f}
- atr_stop_bounds_pct: {atr_stop_min:.1f}-{atr_stop_max:.1f}

MODEL CONTEXT (calibrated & return space)
- p_up_h10: {p_up:.3f}
- y_ens_ret_h10: {y_ens:+.4f}
- bands_norm_h10: {bandw_norm:.2f}
- coverage_h10: {coverage:.2f}
- health:
  - mae_model_h10: {mae_model:.4f}
  - mae_flat_h10: {mae_flat:.4f}
  - mae_slope_h10: {mae_slope:.4f}

REGIME
- vol: {regime_vol}
- trend: {regime_trend}
- r2_50: {r2_50:.3f}

EVENTS
- earnings_in_days: {earn_in_days}
- large_gap_flag: {gap_flag}

FUNDAMENTALS (optional but helpful)
- pe: {pe}
- market_cap_b: {market_cap_b:.1f}
- dividend_yield: {div_yield:.3f}
- sector: {sector}
- beta: {beta:.2f}

NEWS (≤ close; most recent first; keep to ≤12 items)
{news_lines}

OUTPUT SCHEMA (STRICT JSON ONLY)
{{
  "schema": "ai_trade.v1",
  "symbol": "{symbol}",
  "asof": "{asof}",
  "horizon_days": 10,
  "action": "BUY|SELL|PASS",
  "entry_price": {price:.2f},
  "stop_loss": null,
  "take_profit": null,
  "confidence": 0.00,
  "uncertainty": "LOW|MED|HIGH",
  "risk_reward": null,
  "rationales": [],
  "risk_flags": [],
  "supporting_news_ids": []
}}

CONSTRAINTS
- If "action":"PASS", set stop_loss, take_profit, risk_reward to null and confidence ≤ 0.35.
- If trade (BUY/SELL):
  - stop_loss must yield a distance 1.0%–5.0% from entry and within atr_stop_bounds_pct.
  - take_profit must imply risk_reward ≥ 1.5.
- "uncertainty" mapping guideline:
  - bands_norm_h10 ≤ 0.95 → "LOW"
  - 0.95 < bands_norm_h10 < 1.20 → "MED"
  - ≥ 1.20 → "HIGH"
- Favor direction with model expectation:
  - If y_ens_ret_h10 > 0 and p_up_h10 ≥ 0.60 → bias BUY.
  - If y_ens_ret_h10 < 0 and p_up_h10 ≤ 0.40 → bias SELL.
- Health gate:
  - If coverage_h10 < 0.75 OR mae_model_h10 ≥ min(mae_flat_h10, mae_slope_h10) → prefer "PASS" unless news is strongly aligned AND uncertainty is LOW.

RETURN ONLY THE JSON. DO NOT WRITE ANY EXPLANATION."""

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

def call_llm(symbol, asof, price_ctx, model_ctx, regime_ctx, news_items, fundamentals=None):
    """Call LLM to analyze news and generate trade recommendation."""
    # Initialize OpenAI client
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        logger.error("OPENAI_API_KEY not found")
        return _default_pass_response(symbol, asof)
    
    client = OpenAI(api_key=api_key)
    
    try:
        # Extract fundamentals or use defaults
        fund = fundamentals or {}
        pe = fund.get('pe_ratio', 'N/A')
        market_cap = fund.get('market_cap', 'N/A')
        div_yield = fund.get('dividend_yield', 0.0)
        sector = fund.get('sector', 'N/A')
        beta = fund.get('beta', 1.0)
        
        # Convert market cap to billions
        try:
            market_cap_b = float(market_cap) / 1e9 if market_cap != 'N/A' else 0.0
        except:
            market_cap_b = 0.0
            
        # ATR bounds for stops
        atr_pct = regime_ctx["atr_pct_14"]
        atr_stop_min = max(1.0, atr_pct * 75)  # 1.5% min
        atr_stop_max = min(5.0, atr_pct * 150)  # 3.5% max
        
        # Format prompt with enhanced parameters
        user = USER_TMPL.format(
            asof=asof, symbol=symbol, price=price_ctx["close"],
            atr_pct=atr_pct, 
            atr_stop_min=atr_stop_min, atr_stop_max=atr_stop_max,
            p_up=model_ctx["p_up_h10"], y_ens=model_ctx["y_ens_ret_h10"],
            bandw_norm=model_ctx["bandw_norm_h10"], 
            coverage=model_ctx.get("coverage_h10", 0.8),
            mae_flat=model_ctx["mae_flat_h10"],
            mae_model=model_ctx["mae_model_h10"],
            mae_slope=model_ctx.get("mae_slope_h10", model_ctx["mae_flat_h10"]),
            regime_vol=regime_ctx["regime"].get("vol", "med"),
            regime_trend=regime_ctx["regime"].get("trend", "chop"),
            r2_50=regime_ctx.get("r2_50", 0.5),
            earn_in_days=price_ctx.get("earn_in_days", "null"),
            gap_flag=str(abs(price_ctx.get("gap_open_pct", 0.0)) > 2.0).lower(),
            gap_open_pct=price_ctx.get("gap_open_pct", 0.0),
            pe=pe if pe != 'N/A' else 'null',
            market_cap_b=market_cap_b,
            div_yield=float(div_yield) if div_yield != 'N/A' else 0.0,
            sector=sector,
            beta=float(beta) if beta != 'N/A' else 1.0,
            news_lines=_format_news(news_items)
        )
        
        # Call OpenAI API using gpt-4o (most reliable model for structured JSON)
        response = client.chat.completions.create(
            model="gpt-4o",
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
        if data.get("schema") not in ["llm_trade.v1", "ai_trade.v1"]:
            logger.error(f"Invalid schema: {data.get('schema')}")
            return _default_pass_response(symbol, asof)
        
        # Save raw LLM output for audit
        _save_llm_log(data, symbol, asof)
        
        # Extract action from either old or new schema
        action = data.get('action', data.get('direction', 'PASS'))
        logger.info(f"LLM analysis for {symbol}: {action} (conf: {data.get('confidence', 0.0)})")
        return data
        
    except Exception as e:
        logger.error(f"LLM call failed for {symbol}: {e}")
        return _default_pass_response(symbol, asof)

def _default_pass_response(symbol, asof):
    """Return default PASS response on errors."""
    return {
        "schema": "ai_trade.v1",
        "symbol": symbol,
        "asof": asof,
        "horizon_days": 10,
        "action": "PASS",
        "entry_price": 0.0,
        "stop_loss": None,
        "take_profit": None,
        "confidence": 0.0,
        "uncertainty": "HIGH",
        "risk_reward": None,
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