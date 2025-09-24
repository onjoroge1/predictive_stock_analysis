"""
Main decision system - glue that combines models + news + LLM → trade decisions.
"""

import logging
import json
import os
from datetime import datetime, date
from typing import Dict, Any, Optional

# Local imports
from news_local import load_news, get_recent_news
from news_llm import call_llm
from ensemble import blend_returns, cond_mean_from_lgbm, ensemble_confidence
from regime import regime_summary, earnings_window_flag, market_stress_indicators, regime_risk_adjustment
from policy import consensus_decision, save_decision

logger = logging.getLogger(__name__)

class DecisionEngine:
    """Main decision engine that orchestrates the entire pipeline."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
    def run_for_symbol(self, symbol: str, asof: str, model_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run complete decision pipeline for a single symbol."""
        
        try:
            logger.info(f"Running decision pipeline for {symbol} on {asof}")
            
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
            
            # 6. LLM analysis
            llm_result = call_llm(
                symbol=symbol,
                asof=asof,
                price_ctx=self._extract_price_context(model_data),
                model_ctx=model_ctx,
                regime_ctx={"atr_pct_14": model_data.get("atr_pct_14", 0.025), "regime": regime_ctx},
                news_items=news_items
            )
            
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
            
            return {
                "symbol": symbol,
                "asof": asof,
                "decision": decision,
                "context": full_ctx,
                "ensemble_return": ensemble_ret,
                "news_count": len(news_items),
                "llm_direction": llm_result.get("direction", "PASS"),
                "llm_confidence": llm_result.get("confidence", 0.0)
            }
            
        except Exception as e:
            logger.error(f"Decision pipeline failed for {symbol}: {e}")
            return {
                "symbol": symbol,
                "asof": asof, 
                "decision": {"decision": "NO-TRADE", "reason": "pipeline_error", "details": str(e)},
                "error": str(e)
            }
    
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
    # Example usage
    symbols = ["AAPL", "MSFT", "UBER", "GOOGL", "TSLA"]
    results = run_daily_decisions(symbols)
    
    for symbol, result in results.items():
        decision = result["decision"]
        print(f"{symbol}: {decision['decision']} "
              f"(size: {decision.get('size', 0):.2f}, "
              f"reason: {decision.get('reason', 'N/A')})")