#!/usr/bin/env python3
"""Validate the minimum contract for an EM reconstruction project config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ALLOWED_KINDS = {"image", "probability", "affinity", "semantic_label", "instance_label", "point_cloud", "mesh", "membrane_probability"}
ALLOWED_AXES = {"zyx", "xyz", "czyx", "zyxc", "cxyz", "xyzc"}


def load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install PyYAML or provide JSON configuration") from exc
    return yaml.safe_load(text)


def validate(config: dict) -> list[str]:
    errors = []
    inp = config.get("input", {})
    for key in ("path", "format", "data_kind", "axis_order", "voxel_size", "voxel_unit", "offset"):
        if key not in inp:
            errors.append(f"input.{key} is required")
    if inp.get("data_kind") not in ALLOWED_KINDS:
        errors.append(f"input.data_kind must be one of {sorted(ALLOWED_KINDS)}")
    axis = inp.get("axis_order")
    if axis not in ALLOWED_AXES:
        errors.append(f"input.axis_order must be one of {sorted(ALLOWED_AXES)}")
    spatial_dims = 3
    for key in ("voxel_size", "offset"):
        value = inp.get(key)
        if value is not None and (not isinstance(value, list) or len(value) != spatial_dims):
            errors.append(f"input.{key} must contain three spatial values")
    tiling = config.get("tiling")
    if tiling:
        patch = tiling.get("patch_size")
        overlap = tiling.get("overlap")
        if not (isinstance(patch, list) and isinstance(overlap, list) and len(patch) == len(overlap) == 3):
            errors.append("tiling.patch_size and tiling.overlap must contain three values")
        elif any(p <= 0 or o < 0 or o >= p for p, o in zip(patch, overlap)):
            errors.append("each patch size must be positive and overlap must satisfy 0 <= overlap < patch")
    if config.get("execution", {}).get("overwrite") is True and config.get("execution", {}).get("dry_run") is not True:
        errors.append("overwrite=true requires dry_run=true for initial review")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    errors = validate(load_config(args.config))
    print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
