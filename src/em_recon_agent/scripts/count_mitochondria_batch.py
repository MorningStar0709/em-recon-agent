"""批量线粒体计数：对输出目录中所有 HDF5 预测文件逐一计数并汇总。

用法:
    python count_mitochondria_batch.py --pred-dir outputs/mitonet_pred --output counts.json

输出 JSON 格式:
    {
        "total_volumes": 16,
        "total_mitochondria": 1234,
        "per_volume": [
            {"volume": "0", "count": 85, "raw_components": 120, ...},
            ...
        ]
    }
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def count_batch(
    pred_dir: str | Path,
    threshold: float = 0.5,
    min_size: int = 200,
) -> dict[str, Any]:
    """对目录中所有 HDF5 预测文件批量计数。

    Args:
        pred_dir: 预测 HDF5 文件所在目录。
        threshold: 二值化阈值。
        min_size: 最小连通分量体积（体素）。

    Returns:
        汇总字典，包含 per_volume 列表。
    """
    import h5py
    import numpy as np
    from scipy import ndimage  # type: ignore[import-untyped]

    pred_path = Path(pred_dir)
    def _sort_key(p: Path) -> tuple[int, int | str]:
        vol_id = p.stem.split("_")[0]
        return (0, int(vol_id)) if vol_id.isdigit() else (1, p.stem)

    h5_files = sorted(pred_path.glob("*_pred.h5"), key=_sort_key)

    if not h5_files:
        return {"error": f"No *_pred.h5 files found in {pred_dir}", "total_volumes": 0}

    per_volume: list[dict[str, Any]] = []
    total_mito = 0

    for h5_file in h5_files:
        volume_id = h5_file.stem.replace("_pred", "")

        with h5py.File(str(h5_file), "r") as f:
            keys = list(f.keys())
            if not keys:
                per_volume.append({"volume": volume_id, "count": 0, "error": "empty HDF5"})
                continue
            dataset = f[keys[0]]
            assert isinstance(dataset, h5py.Dataset)
            data: np.ndarray = dataset[()]  # type: ignore[assignment]

        # 二值化 + 连通分量
        binary = data > threshold
        labeled, num_features = ndimage.label(binary)

        # 过滤微小连通分量
        if num_features > 0:
            component_sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
            valid_count = int(sum(1 for s in component_sizes if s >= min_size))
        else:
            valid_count = 0

        total_mito += valid_count
        per_volume.append({
            "volume": volume_id,
            "count": valid_count,
            "raw_components": int(num_features),
            "positive_voxels": int(binary.sum()),
            "positive_ratio": round(float(binary.sum() / data.size), 6),
        })
        logger.info("  %s: %d mitochondria (raw=%d)", volume_id, valid_count, num_features)

    result = {
        "total_volumes": len(h5_files),
        "total_mitochondria": total_mito,
        "threshold": threshold,
        "min_size": min_size,
        "per_volume": per_volume,
    }
    return result


def main() -> None:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(
        description="Batch count mitochondria from prediction HDF5 dir"
    )
    parser.add_argument("--pred-dir", required=True, help="Directory containing *_pred.h5 files")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold")
    parser.add_argument("--min-size", type=int, default=200, help="Min component size (voxels)")
    parser.add_argument("--output", help="Output JSON file path (optional)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [Count] %(message)s")

    result = count_batch(args.pred_dir, args.threshold, args.min_size)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("Counts written to %s", output_path)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
