#!/usr/bin/env python3
"""
Minimal schema validator for DecisionBundle v1
Usage: python tools/validate_bundle.py path1.json path2.json ...
"""
import json, sys
import pathlib

REQ = {"schema","asof","symbol","interval","price_close","horizons","health","regime","decision"}
H_REQ = {"pred_ret","p50_ret"}  # p10/p90 optional (fallback may omit)

def validate(path):
    """Validate a single DecisionBundle JSON file."""
    try:
        d = json.load(open(path))
        
        # Check schema version
        if d.get("schema") != "decision_bundle.v1":
            print(f"ERROR {path}: Invalid schema '{d.get('schema')}', expected 'decision_bundle.v1'")
            return False
            
        # Check required top-level fields
        missing = REQ - set(d.keys())
        if missing:
            print(f"ERROR {path}: Missing required fields: {missing}")
            return False
            
        # Check horizons have required fields
        for k in ("5","10","20"):
            if k not in d["horizons"]:
                print(f"ERROR {path}: Missing horizon '{k}'")
                return False
                
            h = d["horizons"][k]
            h_missing = H_REQ - set(h.keys())
            if h_missing:
                print(f"ERROR {path}: Horizon '{k}' missing fields: {h_missing}")
                return False
                
        print(f"OK {path}: Valid DecisionBundle v1")
        return True
        
    except Exception as e:
        print(f"ERROR {path}: {e}")
        return False

if __name__=="__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate_bundle.py file1.json file2.json ...")
        sys.exit(1)
        
    ok = all(validate(p) for p in sys.argv[1:])
    print(f"\nValidation {'PASSED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)