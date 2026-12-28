#!/usr/bin/env python3
"""Check a JSON case manifest for missing pairs and split leakage."""
import argparse, json
from collections import defaultdict
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("manifest",type=Path); p.add_argument("--check-files",action="store_true"); a=p.parse_args(); cases=json.loads(a.manifest.read_text(encoding="utf-8")); errors=[]; seen={}; specimen_splits=defaultdict(set)
    if not isinstance(cases,list): raise SystemExit("manifest must be a JSON list")
    for i,c in enumerate(cases):
        for k in ("case_id","specimen_id","image","label","split"):
            if not c.get(k): errors.append(f"case[{i}] missing {k}")
        cid=c.get("case_id");
        if cid in seen: errors.append(f"duplicate case_id {cid}")
        seen[cid]=i; specimen_splits[c.get("specimen_id")].add(c.get("split"))
        if a.check_files:
            for k in ("image","label"):
                if c.get(k) and not Path(c[k]).exists(): errors.append(f"missing file {c[k]}")
    for specimen,splits in specimen_splits.items():
        if len(splits)>1: errors.append(f"specimen leakage: {specimen} occurs in {sorted(splits)}")
    print(json.dumps({"valid":not errors,"case_count":len(cases),"errors":errors},indent=2)); return 0 if not errors else 2
if __name__ == "__main__": raise SystemExit(main())
