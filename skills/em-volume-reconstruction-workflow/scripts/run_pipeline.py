#!/usr/bin/env python3
"""Render a reviewable dry-run stage plan from a validated project config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from validate_config import load_config, validate

ROUTES = {
    "inspect": "em-volume-reconstruction-workflow",
    "convert": "em-volume-convert",
    "tile": "em-volume-tile",
    "infer": "external-model",
    "merge_prediction": "em-volume-tile",
    "reconstruct": "em-instance-reconstruct",
    "postprocess": "em-segmentation-postprocess",
    "validate": "em-segmentation-postprocess",
    "evaluate": "em-segmentation-evaluate",
    "analyze": "em-morphology-analyze",
    "publish": "em-neuroglancer-publish",
    "register": "em-pointcloud-register",
    "prepare_dataset": "em-dataset-prepare",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    errors = validate(config)
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, indent=2))
        return 2
    stages = config.get("stages", ["inspect"])
    unknown = [stage for stage in stages if stage not in ROUTES]
    plan = [{"order": i + 1, "stage": stage, "owner": ROUTES.get(stage, "unknown"), "status": "planned"} for i, stage in enumerate(stages)]
    print(json.dumps({"mode": "dry-run", "config": str(args.config.resolve()), "unknown_stages": unknown, "plan": plan}, indent=2))
    return 2 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
