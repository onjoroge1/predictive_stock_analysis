"""
Health monitoring for the stock prediction system
"""
import pathlib
import json
import time
from typing import Dict, Any

def health() -> Dict[str, Any]:
    """Check system health status."""
    today = time.strftime("%Y-%m-%d")
    root = pathlib.Path("artifacts/decisions")
    statuses = {}
    
    for sym in ["AAPL","MSFT","UBER","GOOGL","TSLA"]:
        p = root / f"{today}_{sym}.json"
        if not p.exists():
            statuses[sym] = {"status":"missing", "reason": "No decision bundle for today"}
            continue
            
        try:
            d = json.loads(p.read_text())
            
            # Validate schema
            if d.get("schema") != "decision_bundle.v1":
                statuses[sym] = {"status":"error", "reason": f"Invalid schema: {d.get('schema')}"}
                continue
                
            # Check coverage
            coverage = d.get("health", {}).get("10", {}).get("coverage", 0)
            coverage_ok = coverage >= 0.75
            
            # Check decision validity
            decision = d.get("decision", {}).get("decision", "")
            decision_ok = decision in ("NO-TRADE","LONG","SHORT")
            
            # Overall status
            if coverage_ok and decision_ok:
                statuses[sym] = {"status":"ok", "coverage": coverage, "decision": decision}
            else:
                reasons = []
                if not coverage_ok:
                    reasons.append(f"coverage={coverage:.2f}<0.75")
                if not decision_ok:
                    reasons.append(f"invalid decision='{decision}'")
                statuses[sym] = {"status":"degraded", "reason": "; ".join(reasons)}
                
        except Exception as e:
            statuses[sym] = {"status":"error","msg":str(e)}
    
    # Overall service status
    all_ok = all(s.get("status") == "ok" for s in statuses.values())
    any_missing = any(s.get("status") == "missing" for s in statuses.values())
    
    if all_ok:
        service_status = "healthy"
    elif any_missing:
        service_status = "degraded"
    else:
        service_status = "operational"
    
    return {
        "service": service_status,
        "timestamp": today,
        "symbols": statuses
    }