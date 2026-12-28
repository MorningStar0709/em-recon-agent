#!/usr/bin/env python3
"""Check whether a proposed maximum label fits an integer dtype."""
import argparse, json, numpy as np
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("max_id",type=int); p.add_argument("--dtype",default="uint64"); a=p.parse_args()
    dt=np.dtype(a.dtype)
    if not np.issubdtype(dt,np.integer): raise SystemExit("dtype must be integer")
    lim=np.iinfo(dt); ok=lim.min<=a.max_id<=lim.max
    print(json.dumps({"dtype":str(dt),"max_id":a.max_id,"capacity_max":int(lim.max),"safe":ok},indent=2)); return 0 if ok else 2
if __name__ == "__main__": raise SystemExit(main())
