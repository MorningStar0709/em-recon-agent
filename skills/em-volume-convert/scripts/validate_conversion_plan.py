#!/usr/bin/env python3
"""Validate a JSON conversion plan without touching source data."""
import argparse, json
from pathlib import Path

REQUIRED = ("source", "target", "source_format", "target_format", "data_kind", "axis_order", "voxel_size", "voxel_unit", "offset")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("plan",type=Path); a=p.parse_args()
    c=json.loads(a.plan.read_text(encoding="utf-8")); errors=[f"missing {k}" for k in REQUIRED if k not in c]
    if c.get("source") == c.get("target"): errors.append("source and target must differ")
    if c.get("data_kind") in {"semantic_label","instance_label"} and c.get("interpolation","nearest") != "nearest": errors.append("labels require nearest interpolation")
    print(json.dumps({"valid":not errors,"errors":errors},indent=2)); return 0 if not errors else 2
if __name__ == "__main__": raise SystemExit(main())
