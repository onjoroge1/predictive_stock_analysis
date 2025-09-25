"""
Policy engine that fuses model predictions + LLM analysis → trade decisions.
"""

import logging
import json
from typing import Dict, Any

logger = logging.getLogger(__name__)

def uncertainty_penalty(bandw_norm: float):
    """Calculate uncertainty penalty from normalized band width."""
    x = max(0.0, bandw_norm - 1.0)
    return min(1.0, x)  # 0..1 scale

def consensus_decision(symbol: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Generate consensus trading decision from model + LLM analysis."""
    try:
        # Unpack context with defensive defaults
        model = ctx.get("model") or {}
        health = ctx.get("health") or {}
        regime = ctx.get("regime") or {}
        flags = ctx.get("flags") or {}
        llm = ctx.get("llm") or {}
        price = ctx.get("price") or {}
        
        # Build OpenAI call status FIRST (before any early exits)
        def build_openai_status():
            if llm and (llm.get('action') or llm.get('direction')):
                llm_action = llm.get('action') or llm.get('direction', 'PASS')
                llm_conf = llm.get('confidence', 0.0)
                if llm_conf > 1.0:  # Convert percentage to decimal
                    llm_conf = llm_conf / 100.0
                if llm.get('risk_flags') and 'llm_error' in llm.get('risk_flags', []):
                    return "OpenAI: error"
                else:
                    return f"OpenAI: {llm_action}@{llm_conf:.0%}"
            else:
                return "OpenAI: no-call"
        
        p_up = model["p_up_h10"]
        y_ens = model["y_ens_ret_h10"] 
        bandw = model["bandw_norm_h10"]
        
        # Health checks - hard requirements unless very strong signal
        cov_ok = health.get("coverage_h10", 0.0) >= 0.75
        beats_baseline = (health.get("mae_model_h10", 999) < 
                         min(health.get("mae_flat_h10", 999), health.get("mae_slope_h10", 999)))
        
        # Check very strong signal before health gates (early calculation for override)
        very_strong_early = (p_up >= 0.80 and y_ens is not None and abs(y_ens) >= 0.012)
        
        if (not cov_ok or not beats_baseline) and not very_strong_early:
            return {
                "decision": "NO-TRADE",
                "reason": f"{build_openai_status()}, model_health: cov_ok={cov_ok}, beats_baseline={beats_baseline}",
                "size": 0.0,
                "stop_pct": 0.0,
                "tp_pct": 0.0
            }
        
        # Calculate model score
        up_score = (p_up - 0.5) * 2.0  # -1 to +1 scale
        pen = 1 - 0.5 * uncertainty_penalty(bandw)
        model_score = up_score * pen
        
        # Calculate LLM score with safe access - handle both old and new schema
        llm_score = 0.0
        # Check for direction (old schema) or action (ai_trade.v1 schema)
        direction = llm.get("direction") or llm.get("action", "PASS")
        # Map action format to direction format for consistency
        if direction == "BUY":
            direction = "LONG"
        elif direction == "SELL":
            direction = "SHORT"
        confidence = llm.get("confidence", 0.0)
        # Convert confidence to decimal if it's percentage
        if confidence > 1.0:
            confidence = confidence / 100.0
        
        if direction == "LONG":
            llm_score = +confidence
        elif direction == "SHORT":
            llm_score = -confidence
        # PASS keeps llm_score = 0
        
        # Veto on strong conflict
        if (model_score * llm_score < 0) and (abs(llm_score) >= 0.5):
            return {
                "decision": "NO-TRADE", 
                "reason": f"{build_openai_status()}, llm_veto model_score={model_score:.3f}, llm_score={llm_score:.3f}",
                "size": 0.0,
                "stop_pct": 0.0,
                "tp_pct": 0.0
            }
        
        # Combine scores
        final_score = 0.6 * model_score + 0.4 * llm_score
        
        # Strong signal thresholds - allow very strong signals to override gates
        STRONG_PROB = 0.80       # very strong model probability
        STRONG_RET = 0.012       # ~+1.2% expected 10d return
        UNCERT_CEIL = 1.25       # high uncertainty threshold
        
        # Check for very strong signals that override strict gates
        very_strong = (p_up >= STRONG_PROB and y_ens is not None and abs(y_ens) >= STRONG_RET)
        
        # Trading gates
        reg_vol = regime.get("vol", "med")
        reg_trend = regime.get("trend", "chop") 
        earnings_risk = flags.get("earnings_window", False)
        
        # Lower probability gate but allow very strong signals through
        if p_up < 0.60 and not very_strong:
            return {"decision": "NO-TRADE", "reason": f"{build_openai_status()}, low_prob p_up={p_up:.3f}", "size": 0.0, "stop_pct": 0.0, "tp_pct": 0.0}
            
        # Uncertainty gate - allow very strong signals to override
        if bandw > UNCERT_CEIL and not very_strong:
            return {"decision": "NO-TRADE", "reason": f"{build_openai_status()}, uncertain bandw={bandw:.2f}, p_up={p_up:.3f}", "size": 0.0, "stop_pct": 0.0, "tp_pct": 0.0}
            
        if reg_vol == "high" and p_up < 0.66:
            return {"decision": "NO-TRADE", "reason": f"{build_openai_status()}, hi_vol + p_up={p_up:.3f}", "size": 0.0, "stop_pct": 0.0, "tp_pct": 0.0}
            
        if earnings_risk and llm_score < -0.2:
            return {"decision": "NO-TRADE", "reason": f"{build_openai_status()}, earnings_risk + negative_llm={llm_score:.3f}", 
                   "size": 0.0, "stop_pct": 0.0, "tp_pct": 0.0}
        
        # Position sizing
        base_size = min(1.25, max(0.0, 0.5 + final_score))
        size_multiplier = 1.0
        
        # Regime adjustments
        if reg_vol == "high":
            size_multiplier *= 0.5
        if reg_trend == "chop" and bandw > 1.1:
            size_multiplier *= 0.7
        if direction == "PASS" or direction == "NO-TRADE":
            size_multiplier *= 0.8
        
        # LLM conviction bonus
        if abs(llm_score) >= 0.6 and (final_score * llm_score > 0):
            size_multiplier = min(1.25, size_multiplier + 0.2)
            
        final_size = base_size * size_multiplier
        
        # Risk management - stops and take profits
        atr_pct = price.get("atr_pct_14", 0.025)
        
        def clamp(x, a, b):
            return max(a, min(b, x))
            
        stop_pct = clamp(0.75 * atr_pct, 0.015, 0.035)
        tp_pct = max(stop_pct * 1.7, 0.025)
        
        # Use LLM stops/TPs if reasonable
        if llm.get("stop", {}).get("type") == "percent":
            v = llm["stop"]["value"]
            if 0.01 <= v <= 0.05:
                stop_pct = v
                
        if llm.get("take_profit", {}).get("type") == "percent":
            v = llm["take_profit"]["value"]
            if v >= stop_pct * 1.5:
                tp_pct = v
        
        # Final direction
        direction = "LONG" if y_ens > 0 else "SHORT"
        
        # Create detailed reason based on LLM call status and decision factors
        reason_parts = []
        
        # Add OpenAI status (already computed)
        reason_parts.append(build_openai_status())
        
        # Check if LLM was called for driver analysis
        llm_called = llm and (llm.get('action') or llm.get('direction'))
            
        # Add decision driver information with more context
        if very_strong:
            reason_parts.append(f"strong-signal p_up={p_up:.1%}")
        elif abs(model_score) > 0.3 and abs(model_score) > abs(llm_score):
            reason_parts.append(f"model-driven ms={model_score:.2f}")
        elif abs(llm_score) > abs(model_score) and llm_called:
            reason_parts.append(f"llm-driven ls={llm_score:.2f}")
        elif abs(model_score) > 0.1 and abs(llm_score) > 0.1:
            reason_parts.append(f"consensus ms={model_score:.2f}/ls={llm_score:.2f}")
        else:
            reason_parts.append(f"weak-signals")
            
        # Add final score context
        reason_parts.append(f"score={final_score:.2f}")
        
        detailed_reason = ", ".join(reason_parts)
        
        # Decision result with only valid Decision constructor fields
        result = {
            "decision": direction,
            "size": round(final_size, 2),
            "stop_pct": round(stop_pct, 4),
            "tp_pct": round(tp_pct, 4),
            "final_score": round(final_score, 3),
            "reason": detailed_reason
        }
        
        # Log components separately (don't pass to Decision constructor)
        logger.debug(f"{symbol} components: model_score={model_score:.3f}, llm_score={llm_score:.3f}, size_mult={size_multiplier:.3f}")
        
        logger.info(f"{symbol} decision: {direction} size={final_size:.2f} "
                   f"(scores: model={model_score:.3f}, llm={llm_score:.3f}, final={final_score:.3f})")
        
        return result
        
    except Exception as e:
        logger.error(f"Policy decision failed for {symbol}: {e}")
        # Even in error cases, try to build OpenAI status if possible
        try:
            llm = ctx.get("llm") or {}
            if llm and (llm.get('action') or llm.get('direction')):
                llm_action = llm.get('action') or llm.get('direction', 'PASS')
                error_reason = f"OpenAI: {llm_action}, policy_error: {str(e)[:30]}"
            else:
                error_reason = f"OpenAI: no-call, policy_error: {str(e)[:40]}"
        except:
            error_reason = f"policy_error: {str(e)[:50]}"
        return {"decision": "NO-TRADE", "reason": error_reason, "size": 0.0, "stop_pct": 0.0, "tp_pct": 0.0}

def save_decision(symbol: str, asof: str, inputs: Dict, llm_data: Dict, decision: Dict):
    """Save decision to artifacts for backtesting and audit."""
    import pathlib
    
    decision_data = {
        "schema": "decision.v1",
        "asof": asof,
        "symbol": symbol,
        "inputs": inputs,
        "llm": llm_data,
        "decision": decision,
        "timestamp": asof
    }
    
    try:
        decision_path = pathlib.Path(f"artifacts/decisions/{asof}_{symbol}.json")
        decision_path.parent.mkdir(parents=True, exist_ok=True)
        
        with decision_path.open('w') as f:
            json.dump(decision_data, f, indent=2)
            
        logger.info(f"Saved decision for {symbol}: {decision_path}")
        
    except Exception as e:
        logger.error(f"Failed to save decision for {symbol}: {e}")
    
    return decision_data

if __name__ == "__main__":
    # Example usage
    print("Policy engine ready")