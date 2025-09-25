"""
Main decision system - glue that combines models + news + LLM → trade decisions.
"""

import logging
import json
import os
from datetime import datetime, date
from typing import Dict, Any, Optional

# Local imports
try:
    from news_local import load_news, get_recent_news
    from news_llm import call_llm
    from ensemble import blend_returns, cond_mean_from_lgbm, ensemble_confidence
    from regime import regime_summary, earnings_window_flag, market_stress_indicators, regime_risk_adjustment
    from policy import consensus_decision, save_decision
except ImportError as e:
    # Fallback for modules that may not exist
    def load_news(symbol, asof): return []
    def get_recent_news(symbol, days_back=2): return []
    def call_llm(**kwargs): return {"direction": "PASS", "confidence": 0.0, "schema": "llm_trade.v1"}
    def blend_returns(*args): return 0.0
    def cond_mean_from_lgbm(*args): return 0.0
    def ensemble_confidence(*args): return 1.0
    def earnings_window_flag(*args): return False
    def market_stress_indicators(*args): return {}
    def regime_risk_adjustment(*args, **kwargs): return {"vol": "med", "trend": "chop"}
    def regime_summary(atr_pct_14=None, slope50=None, r2_50=None, q33=None, q66=None, **kwargs): return {"vol": "med", "trend": "chop"}
    def consensus_decision(*args): return {"decision": "NO-TRADE", "size": 0.0, "stop_pct": 0.0, "tp_pct": 0.0}
    def save_decision(*args): pass

from src.contracts import DecisionBundle, Horizon, ModelHealth, RegimeInfo, Decision, LLMTradeJSON, to_dict
from src.paths import p_decisions
import numpy as np
import pathlib

logger = logging.getLogger(__name__)

class DecisionEngine:
    """Main decision engine that orchestrates the entire pipeline."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
    def run_for_symbol(self, symbol: str, asof: str, model_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run complete decision pipeline for a single symbol."""
        
        try:
            logger.info(f"Running decision pipeline for {symbol} on {asof}")
            
            # Validate input data
            if not model_data:
                logger.error(f"No model data provided for {symbol}")
                return self._create_error_result(symbol, "No model data available")
                
            # 1. Extract model outputs
            model_ctx = self._extract_model_context(model_data)
            
            # 2. Calculate ensemble prediction
            ensemble_ret = self._calculate_ensemble(model_data)
            model_ctx["y_ens_ret_h10"] = ensemble_ret
            
            # 3. Regime analysis
            regime_ctx = self._analyze_regime(model_data)
            
            # 4. Event flags
            flags_ctx = self._extract_flags(model_data)
            
            # 5. Load and analyze news
            news_items = load_news(symbol, asof)
            if not news_items:
                # Fallback to recent news if no news for exact date
                news_items = get_recent_news(symbol, days_back=2)
            
            # 6. Load fundamentals data
            from src.load_fundamentals import get_recent_fundamentals
            fundamentals = get_recent_fundamentals(symbol)
            
            # 6. LLM analysis with safety checks
            try:
                llm_result = call_llm(
                    symbol=symbol,
                    asof=asof,
                    price_ctx=self._extract_price_context(model_data),
                    model_ctx=model_ctx,
                    regime_ctx={"atr_pct_14": model_data.get("atr_pct_14", 0.025), "regime": regime_ctx},
                    news_items=news_items,
                    fundamentals=fundamentals
                )
                
                # Ensure LLM result has required schema and normalize format
                if not llm_result or not isinstance(llm_result, dict):
                    logger.warning(f"LLM returned invalid result for {symbol}, using fallback")
                    llm_result = self._create_fallback_llm_result(model_data.get("close", 100.0))
                
                # Normalize LLM format for policy compatibility
                llm_result = self._normalize_llm_format(llm_result, model_data.get("close", 100.0))
                    
            except Exception as e:
                logger.error(f"LLM analysis failed for {symbol}: {e}")
                llm_result = self._create_fallback_llm_result(model_data.get("close", 100.0))
                llm_result = self._normalize_llm_format(llm_result, model_data.get("close", 100.0))
            
            # 7. Health metrics
            health_ctx = self._extract_health_metrics(model_data)
            
            # 8. Compile full context for policy decision
            full_ctx = {
                "model": model_ctx,
                "regime": regime_ctx,
                "flags": flags_ctx,
                "health": health_ctx,
                "llm": llm_result,
                "price": self._extract_price_context(model_data)
            }
            
            # 9. Make policy decision
            decision = consensus_decision(symbol, full_ctx)
            
            # 10. Save decision artifact
            decision_artifact = save_decision(symbol, asof, full_ctx["model"], llm_result, decision)
            
            logger.info(f"Decision for {symbol}: {decision['decision']} "
                       f"(size: {decision.get('size', 0):.2f})")
            
            # 10. Write standardized DecisionBundle
            bundle_dict = self.write_decision_bundle(
                asof=asof,
                symbol=symbol, 
                interval="1day",
                m=model_data,
                y_ens=ensemble_ret,
                bands_h10=model_data.get("conformal_bands_h10", (0.0, 0.0)),
                llm_json=llm_result,
                decision=decision
            )
            
            return bundle_dict
            
        except Exception as e:
            logger.error(f"Decision pipeline failed for {symbol}: {e}")
            # Return enhanced error format compatible with UI
            return {
                "symbol": symbol,
                "asof": asof, 
                "decision": {
                    "decision": "PASS",
                    "size": 0.0,
                    "stop_pct": 0.0,
                    "tp_pct": 0.0,
                    "reason": f"pipeline_error: {str(e)[:100]}"
                },
                "context": {
                    "llm": {
                        "schema": "ai_trade.v1",
                        "action": "PASS",
                        "entry_price": 0.0,
                        "stop_loss": None,
                        "take_profit": None,
                        "confidence": 0.0,
                        "uncertainty": "HIGH",
                        "risk_reward": None,
                        "rationales": [f"System error: {str(e)[:100]}"],
                        "risk_flags": ["system_error"],
                        "supporting_news_ids": []
                    }
                },
                "error": str(e)
            }
    
    def _normalize_llm_format(self, llm_result: Dict[str, Any], current_price: float) -> Dict[str, Any]:
        """Normalize enhanced LLM format to policy-compatible format."""
        if not llm_result:
            return llm_result
            
        # Convert action (BUY/SELL/PASS) to direction (LONG/SHORT/PASS) 
        action = llm_result.get("action", "PASS")
        if action == "BUY":
            direction = "LONG"
        elif action == "SELL":
            direction = "SHORT"
        else:
            direction = "PASS"
            
        # Ensure required fields exist
        llm_result["direction"] = direction
        llm_result["confidence"] = llm_result.get("confidence", 0.0) / 100.0  # Convert percentage to decimal
        
        # Convert stop/take profit to policy format if they exist
        entry_price = llm_result.get("entry_price", current_price)
        
        # Convert absolute prices to percentage format expected by policy
        if llm_result.get("stop_loss") and entry_price > 0:
            stop_pct = abs(entry_price - llm_result["stop_loss"]) / entry_price
            llm_result["stop"] = {"type": "percent", "value": stop_pct}
        else:
            llm_result["stop"] = {"type": "percent", "value": 0.02}  # Default 2%
            
        if llm_result.get("take_profit") and entry_price > 0:
            tp_pct = abs(llm_result["take_profit"] - entry_price) / entry_price  
            llm_result["take_profit"] = {"type": "percent", "value": tp_pct}
        else:
            llm_result["take_profit"] = {"type": "percent", "value": 0.04}  # Default 4%
            
        return llm_result
    
    def _extract_model_context(self, model_data: Dict) -> Dict[str, float]:
        """Extract model prediction context."""
        return {
            "p_up_h10": model_data.get("p_up_h10", 0.5),
            "tcn_ret_h10": model_data.get("tcn_ret_h10", 0.0),
            "slope_ret_h10": model_data.get("slope_ret_h10", 0.0),
            "bandw_norm_h10": model_data.get("bandw_norm_h10", 1.0),
            "mae_flat_h10": model_data.get("mae_flat_h10", 0.03),
            "mae_model_h10": model_data.get("mae_model_h10", 0.025)
        }
    
    def _calculate_ensemble(self, model_data: Dict) -> float:
        """Calculate ensemble return prediction."""
        try:
            # Extract predictions
            preds = {
                "tcn": model_data.get("tcn_ret_h10", 0.0),
                "slope": model_data.get("slope_ret_h10", 0.0),
                "flat": 0.0,
                "lgbm": cond_mean_from_lgbm(
                    model_data.get("p_up_h10", 0.5),
                    model_data.get("mu_up", 0.02),
                    model_data.get("mu_dn", -0.015)
                )
            }
            
            # Extract MAEs
            maes = {
                "tcn": model_data.get("mae_tcn_h10", 0.025),
                "slope": model_data.get("mae_slope_h10", 0.030),
                "flat": model_data.get("mae_flat_h10", 0.028),
                "lgbm": model_data.get("mae_model_h10", 0.022)
            }
            
            ensemble_ret = blend_returns(preds, maes)
            return ensemble_ret
            
        except Exception as e:
            logger.error(f"Ensemble calculation failed: {e}")
            return model_data.get("expected_return", 0.0)
    
    def _analyze_regime(self, model_data: Dict) -> Dict[str, Any]:
        """Analyze market regime."""
        return regime_summary(
            atr_pct_14=model_data.get("atr_pct_14", 0.025),
            slope50=model_data.get("lr_slope_50", 0.0),
            r2_50=model_data.get("lr_r2_50", 0.0),
            q33=model_data.get("atr_q33", 0.020),
            q66=model_data.get("atr_q66", 0.035)
        )
    
    def _extract_flags(self, model_data: Dict) -> Dict[str, Any]:
        """Extract event flags."""
        if not model_data:
            return {"earnings_window": False, "gap_open_pct": 0.0}
        return {
            "earnings_window": earnings_window_flag(model_data.get("earn_in_days")),
            "gap_open_pct": model_data.get("gap_open_pct", 0.0)
        }
    
    def _extract_health_metrics(self, model_data: Dict) -> Dict[str, float]:
        """Extract model health metrics."""
        if not model_data:
            return {"coverage_h10": 0.8, "mae_model_h10": 0.025, "mae_flat_h10": 0.030, "mae_slope_h10": 0.032}
        return {
            "coverage_h10": model_data.get("coverage_h10", 0.8),
            "mae_model_h10": model_data.get("mae_model_h10", 0.025),
            "mae_flat_h10": model_data.get("mae_flat_h10", 0.030),
            "mae_slope_h10": model_data.get("mae_slope_h10", 0.032)
        }
    
    def _extract_price_context(self, model_data: Dict) -> Dict[str, Any]:
        """Extract price context for LLM."""
        if not model_data:
            return {"close": 100.0, "earn_in_days": None, "gap_open_pct": 0.0, "atr_pct_14": 0.025}
        return {
            "close": model_data.get("close", 100.0),
            "earn_in_days": model_data.get("earn_in_days", None),
            "gap_open_pct": model_data.get("gap_open_pct", 0.0),
            "atr_pct_14": model_data.get("atr_pct_14", 0.025)
        }

    def write_decision_bundle(self, asof, symbol, interval, m, y_ens, bands_h10, llm_json, decision):
        """Write standardized DecisionBundle JSON."""
        # Build per-horizon safely
        horizons = {}
        for h in ("5","10","20"):
            pred = m.get(f"pred_ret_h{h}") if h!="10" else y_ens if y_ens is not None else m.get("pred_ret_h10", 0.0)
            horizons[h] = Horizon(
                pred_ret = float(pred or 0.0),
                p10_ret  = m.get(f"p10_ret_h{h}", bands_h10[0] if h=="10" else None),
                p50_ret  = m.get(f"p50_ret_h{h}", pred),
                p90_ret  = m.get(f"p90_ret_h{h}", bands_h10[1] if h=="10" else None),
                p_up     = m.get(f"p_up_h{h}", None),
                bandw_norm = m.get(f"bandw_norm_h{h}", m.get("bandw_norm_h10", 1.0))
            )

        # Health per horizon (may be partially missing)
        health = {}
        for h in ("5","10","20"):
            health[h] = ModelHealth(
                mae_model = m.get(f"mae_model_h{h}"),
                mae_flat  = m.get(f"mae_flat_h{h}"),
                mae_slope = m.get(f"mae_slope_h{h}"),
                coverage  = m.get(f"coverage_h{h}"),
                brier     = m.get(f"brier_h{h}")
            )

        regime = RegimeInfo(
            vol = m.get("regime_vol","med"),
            trend = m.get("regime_trend","chop"),
            r2 = m.get("lr_r2_50"),
            atr_pct_14 = m.get("atr_pct_14")
        )

        llm_obj = None
        if isinstance(llm_json, dict) and llm_json.get("schema","").startswith("llm_trade"):
            try:
                llm_obj = LLMTradeJSON(**llm_json)
            except Exception:
                logger.warning(f"Failed to parse LLM JSON for {symbol}")
                llm_obj = None

        bundle = DecisionBundle(
            schema = "decision_bundle.v1",
            asof = asof,
            symbol = symbol,
            interval = "1day",
            price_close = float(m.get("close", 100.0)),
            horizons = horizons,
            health = health,
            regime = regime,
            llm = llm_obj,
            decision = Decision(**decision)
        ).validate_or_fix()

        # Ensure directories exist
        p_decisions().mkdir(parents=True, exist_ok=True)
        outp = p_decisions() / f"{asof}_{symbol}.json"
        
        bundle_dict = to_dict(bundle)
        outp.write_text(json.dumps(bundle_dict, ensure_ascii=False, indent=2))
        logger.info(f"Wrote DecisionBundle for {symbol} to {outp}")
        
        return bundle_dict

def run_daily_decisions(symbols: list[str], asof: str = None) -> Dict[str, Any]:
    """Run decision pipeline for all symbols."""
    if asof is None:
        asof = date.today().strftime("%Y-%m-%d")
    
    engine = DecisionEngine()
    results = {}
    
    # This would normally integrate with your existing prediction service
    # For now, using placeholder model data
    for symbol in symbols:
        # TODO: Integrate with actual model loading from your prediction service
        model_data = _get_mock_model_data(symbol)  # Replace with real data
        
        result = engine.run_for_symbol(symbol, asof, model_data)
        results[symbol] = result
    
    return results

def _get_mock_model_data(symbol: str) -> Dict[str, Any]:
    """Mock model data - replace with real prediction service integration."""
    import random
    
    return {
        "close": 150.0 + random.uniform(-10, 10),
        "p_up_h10": 0.5 + random.uniform(-0.2, 0.2),
        "tcn_ret_h10": random.uniform(-0.02, 0.02),
        "slope_ret_h10": random.uniform(-0.015, 0.015),
        "bandw_norm_h10": 0.8 + random.uniform(-0.3, 0.5),
        "atr_pct_14": 0.025 + random.uniform(-0.01, 0.015),
        "lr_slope_50": random.uniform(-0.5, 0.5),
        "lr_r2_50": random.uniform(0.1, 0.8),
        "mae_model_h10": 0.022 + random.uniform(-0.005, 0.008),
        "mae_flat_h10": 0.030 + random.uniform(-0.005, 0.005),
        "coverage_h10": 0.75 + random.uniform(-0.1, 0.15),
        "mu_up": 0.02,
        "mu_dn": -0.015,
        "earn_in_days": random.choice([None, -2, -1, 0, 1, 2, 5]),
        "gap_open_pct": random.uniform(-0.05, 0.05),
        "atr_q33": 0.020,
        "atr_q66": 0.035
    }

if __name__ == "__main__":
    import argparse
    import sys
    from datetime import date
    
    parser = argparse.ArgumentParser(description="Stock Decision Engine")
    parser.add_argument("--symbols", required=True, help="Comma-separated symbols (e.g., AAPL,MSFT)")
    parser.add_argument("--asof", default=date.today().strftime("%Y-%m-%d"), help="Date (YYYY-MM-DD)")
    parser.add_argument("--dryrun", action="store_true", help="Dry run mode")
    parser.add_argument("--validate", action="store_true", help="Validate output schema")
    
    args = parser.parse_args()
    symbols = [s.strip() for s in args.symbols.split(",")]
    
    print(f"Running decision engine for {len(symbols)} symbols on {args.asof}")
    
    try:
        engine = DecisionEngine()
        all_valid = True
        
        for symbol in symbols:
            print(f"\nProcessing {symbol}...")
            
            # Get mock data for now - in production, integrate with prediction service
            model_data = _get_mock_model_data(symbol)
            result = engine.run_for_symbol(symbol, args.asof, model_data)
            
            decision = result.get("decision", {})
            print(f"  Decision: {decision.get('decision', 'NO-TRADE')} "
                  f"(size: {decision.get('size', 0):.2f})")
            
            # Validate schema if requested
            if args.validate:
                from src.paths import p_decisions
                bundle_path = p_decisions() / f"{args.asof}_{symbol}.json"
                if bundle_path.exists():
                    try:
                        import subprocess
                        cmd = ["python", "tools/validate_bundle.py", str(bundle_path)]
                        result = subprocess.run(cmd, capture_output=True, text=True)
                        if result.returncode != 0:
                            print(f"  VALIDATION FAILED: {result.stdout}")
                            all_valid = False
                        else:
                            print(f"  VALIDATION PASSED")
                    except Exception as e:
                        print(f"  VALIDATION ERROR: {e}")
                        all_valid = False
                else:
                    print(f"  VALIDATION FAILED: Bundle not found")
                    all_valid = False
        
        print(f"\nSmoke test {'PASSED' if all_valid else 'FAILED'}")
        sys.exit(0 if all_valid else 1)
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)