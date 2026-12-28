#!/usr/bin/env python3
"""Validate a JSON segmentation evaluation plan."""
import argparse, json
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("plan",type=Path); a=p.parse_args(); c=json.loads(a.plan.read_text(encoding="utf-8"))
    required=("prediction","ground_truth","task","metrics","axis_order","voxel_size","voxel_unit","background","ignore_labels","roi")
    errors=[f"missing {k}" for k in required if k not in c]
    if not isinstance(c.get("metrics",[]),list) or not c.get("metrics",[]): errors.append("metrics must be a non-empty list")
    print(json.dumps({"valid":not errors,"errors":errors},indent=2)); return 0 if not errors else 2
if __name__ == "__main__": raise SystemExit(main())
