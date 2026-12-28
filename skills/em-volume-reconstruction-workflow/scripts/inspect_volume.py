#!/usr/bin/env python3
"""Read-only metadata inspection for common volume EM inputs."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


def natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def inspect_path(path: Path, array_key: str | None = None) -> dict:
    result = {"path": str(path.resolve()), "exists": path.exists()}
    if not path.exists():
        return result
    result["kind"] = "directory" if path.is_dir() else "file"
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.is_file()), key=natural_key)
        result.update(file_count=len(files), total_bytes=sum(p.stat().st_size for p in files))
        result["extensions"] = {}
        for item in files:
            suffix = item.suffix.lower() or "<none>"
            result["extensions"][suffix] = result["extensions"].get(suffix, 0) + 1
        result["first_files"] = [p.name for p in files[:5]]
        result["last_files"] = [p.name for p in files[-5:]]
        return result

    result["bytes"] = path.stat().st_size
    suffix = path.suffix.lower()
    if suffix == ".npy":
        import numpy as np
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        result.update(format="npy", shape=list(arr.shape), dtype=str(arr.dtype))
    elif suffix == ".npz":
        import numpy as np
        with np.load(path, allow_pickle=False) as archive:
            keys = list(archive.keys())
            result.update(format="npz", keys=keys)
            key = array_key or (keys[0] if len(keys) == 1 else None)
            if key:
                arr = archive[key]
                result.update(selected_key=key, shape=list(arr.shape), dtype=str(arr.dtype))
    elif suffix in {".h5", ".hdf", ".hdf5"}:
        import h5py
        datasets = {}
        with h5py.File(path, "r") as handle:
            handle.visititems(lambda name, obj: datasets.update({name: {"shape": list(obj.shape), "dtype": str(obj.dtype)}}) if isinstance(obj, h5py.Dataset) else None)
        result.update(format="hdf5", datasets=datasets)
    elif suffix in {".tif", ".tiff"}:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            result.update(format="tiff", shape=list(series.shape), dtype=str(series.dtype), pages=len(tif.pages))
    else:
        result["format"] = suffix.lstrip(".") or "unknown"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--array-key")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect_path(args.path, args.array_key)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + os.linesep, encoding="utf-8")
    print(text)
    return 0 if report["exists"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
