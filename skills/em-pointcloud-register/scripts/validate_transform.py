#!/usr/bin/env python3
"""Validate a JSON 4x4 homogeneous transformation matrix."""
import argparse, json, math
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("matrix",type=Path); a=p.parse_args(); m=json.loads(a.matrix.read_text(encoding="utf-8")); errors=[]
    if not(isinstance(m,list) and len(m)==4 and all(isinstance(r,list) and len(r)==4 for r in m)): errors.append("matrix must be 4x4")
    elif any(abs(x-y)>1e-9 for x,y in zip(m[3],[0,0,0,1])): errors.append("last row must be [0,0,0,1]")
    if not errors and any(not math.isfinite(float(v)) for r in m for v in r): errors.append("matrix contains non-finite values")
    print(json.dumps({"valid":not errors,"errors":errors},indent=2)); return 0 if not errors else 2
if __name__ == "__main__": raise SystemExit(main())
