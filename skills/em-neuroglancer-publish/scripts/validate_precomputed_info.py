#!/usr/bin/env python3
"""Validate essential Neuroglancer Precomputed info fields."""
import argparse, json
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("info",type=Path); a=p.parse_args(); c=json.loads(a.info.read_text(encoding="utf-8")); errors=[]
    if c.get("type") not in {"image","segmentation"}: errors.append("type must be image or segmentation")
    scales=c.get("scales",[])
    if not scales: errors.append("at least one scale is required")
    for i,s in enumerate(scales):
        for k in ("key","size","resolution","voxel_offset","chunk_sizes","encoding"):
            if k not in s: errors.append(f"scales[{i}].{k} is required")
        if any(len(s.get(k,[]))!=3 for k in ("size","resolution","voxel_offset")): errors.append(f"scales[{i}] spatial fields must be xyz triples")
    print(json.dumps({"valid":not errors,"errors":errors},indent=2)); return 0 if not errors else 2
if __name__ == "__main__": raise SystemExit(main())
