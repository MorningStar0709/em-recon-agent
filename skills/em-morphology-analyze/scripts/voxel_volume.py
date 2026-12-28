#!/usr/bin/env python3
"""Convert voxel counts to physical volumes for anisotropic voxels."""
import argparse, json
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("voxel_count",type=int); p.add_argument("--voxel-size",nargs=3,type=float,required=True,metavar=("Z","Y","X")); p.add_argument("--unit",default="nm"); a=p.parse_args()
    one=a.voxel_size[0]*a.voxel_size[1]*a.voxel_size[2]; total=a.voxel_count*one
    report={"voxel_count":a.voxel_count,"voxel_size_zyx":a.voxel_size,"input_volume":total,"input_unit_cubed":a.unit+"^3"}
    if a.unit=="nm": report["volume_um3"]=total/1e9
    print(json.dumps(report,indent=2)); return 0
if __name__ == "__main__": raise SystemExit(main())
