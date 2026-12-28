#!/usr/bin/env python3
"""Create a deterministic JSON patch manifest for a 3-D volume."""
import argparse, itertools, json, math
from pathlib import Path

def starts(length, patch, overlap):
    step=patch-overlap
    if length <= patch: return [0]
    out=list(range(0,length-patch+1,step))
    if out[-1] != length-patch: out.append(length-patch)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shape",nargs=3,type=int,required=True,metavar=("Z","Y","X")); p.add_argument("--patch",nargs=3,type=int,required=True); p.add_argument("--overlap",nargs=3,type=int,default=(0,0,0)); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    if any(n<=0 for n in a.shape+a.patch) or any(o<0 or o>=q for o,q in zip(a.overlap,a.patch)): raise SystemExit("invalid shape/patch/overlap")
    axes=[starts(n,q,o) for n,q,o in zip(a.shape,a.patch,a.overlap)]; patches=[]
    for idx,(z,y,x) in enumerate(itertools.product(*axes)):
        begin=[z,y,x]; end=[min(z+q,n) for z,q,n in zip(begin,a.patch,a.shape)]
        patches.append({"id":f"patch_{idx:06d}","begin_zyx":begin,"end_zyx":end})
    doc={"axis_order":"zyx","shape":a.shape,"patch_size":a.patch,"overlap":a.overlap,"grid_shape":[len(v) for v in axes],"patches":patches}
    a.output.write_text(json.dumps(doc,indent=2)+"\n",encoding="utf-8"); print(json.dumps({"patch_count":len(patches),"grid_shape":doc["grid_shape"],"output":str(a.output)})); return 0
if __name__ == "__main__": raise SystemExit(main())
