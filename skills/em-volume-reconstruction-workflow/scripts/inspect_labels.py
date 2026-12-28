#!/usr/bin/env python3
"""Inspect NPY/NPZ instance labels without modifying them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--array-key")
    parser.add_argument("--background", type=int, default=0)
    parser.add_argument("--max-unique", type=int, default=5_000_000)
    args = parser.parse_args()
    if args.path.suffix.lower() == ".npy":
        arr = np.load(args.path, mmap_mode="r", allow_pickle=False)
    elif args.path.suffix.lower() == ".npz":
        archive = np.load(args.path, allow_pickle=False)
        key = args.array_key or (archive.files[0] if len(archive.files) == 1 else None)
        if key is None:
            raise SystemExit("--array-key is required for multi-array NPZ")
        arr = archive[key]
    else:
        raise SystemExit("First version supports .npy and .npz labels")
    minimum, maximum = int(np.min(arr)), int(np.max(arr))
    report = {"path": str(args.path.resolve()), "shape": list(arr.shape), "dtype": str(arr.dtype), "min_id": minimum, "max_id": maximum, "background": args.background}
    if arr.size <= args.max_unique:
        ids, counts = np.unique(arr, return_counts=True)
        report.update(unique_ids=int(ids.size), object_count=int(ids.size - (args.background in ids)), background_voxels=int(counts[np.where(ids == args.background)[0][0]]) if args.background in ids else 0)
    else:
        report["unique_ids"] = "skipped: array exceeds --max-unique"
    if np.issubdtype(arr.dtype, np.integer):
        report["dtype_capacity"] = int(np.iinfo(arr.dtype).max)
        report["capacity_safe"] = maximum <= np.iinfo(arr.dtype).max
    else:
        report["warning"] = "instance labels should use an integer dtype"
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
