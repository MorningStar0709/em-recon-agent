"""线粒体计数后处理：从预测概率图中计数线粒体实例。

使用阈值化 + 连通分量分析计数独立线粒体。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


def count_mitochondria(
    prediction_path: str | Path,
    threshold: float = 0.5,
    resolution: tuple[float, float, float] | None = None,
    data: np.ndarray | None = None,
) -> dict[str, Any]:
    """从预测概率图中计数线粒体实例。

    Args:
        prediction_path: 预测 HDF5 文件路径。
        threshold: 二值化阈值（默认 0.5）。
        resolution: 体素物理尺寸 (z, y, x) nm，提供时输出物理体积。
        data: 已加载的概率图数组（可选，提供时跳过文件 IO）。

    Returns:
        包含 count, volume_stats 等信息的字典。
    """
    import h5py
    import numpy as np
    from scipy import ndimage  # type: ignore[import-untyped]

    path = Path(prediction_path)
    if data is None:
        if not path.is_file():
            return {"error": f"File not found: {path}", "count": 0}

        with h5py.File(str(path), "r") as f:
            keys = list(f.keys())
            if not keys:
                return {"error": "Empty HDF5 file", "count": 0}

            dataset = f[keys[0]]
            if not isinstance(dataset, h5py.Dataset):
                return {"error": f"First key '{keys[0]}' is not a dataset", "count": 0}
            data = dataset[()]  # type: ignore[assignment]

    if data.size == 0:
        return {"error": "Empty dataset (zero-size array)", "count": 0}

    shape = data.shape
    dtype = str(data.dtype)

    # 二值化
    binary = data > threshold
    total_voxels = int(binary.sum())
    volume_ratio = float(total_voxels / data.size)

    # 连通分量标记
    labeled, num_features = ndimage.label(binary)

    # 过滤微小连通分量（可能是噪声）
    min_size = max(10, data.size // 1_000_000)  # 至少 10 个体素或体积的百万分之一
    component_sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
    valid_count = sum(1 for s in component_sizes if s >= min_size)

    result = {
        "count": int(valid_count),
        "raw_components": int(num_features),
        "filtered_components": int(valid_count),
        "min_component_size": int(min_size),
        "threshold": threshold,
        "volume_shape": list(shape),
        "volume_dtype": dtype,
        "positive_voxels": total_voxels,
        "positive_ratio": round(volume_ratio, 6),
        "mean_probability": round(float(data.mean()), 4),
        "max_probability": round(float(data.max()), 4),
    }

    # 连通域体积分布统计（与 count 口径一致：过滤 min_size 以下噪声分量）
    sizes = np.asarray(component_sizes, dtype=np.float64)
    sizes = sizes[sizes >= min_size]
    if len(sizes) > 0:
        result["component_volume_stats"] = {
            "min": int(sizes.min()),
            "max": int(sizes.max()),
            "median": int(np.median(sizes)),
            "mean": round(float(sizes.mean()), 1),
            "std": round(float(sizes.std()), 1),
            "p25": int(np.percentile(sizes, 25)),
            "p75": int(np.percentile(sizes, 75)),
            "p95": int(np.percentile(sizes, 95)),
            "histogram_bins": np.histogram(sizes, bins=10)[0].tolist(),
        }
    else:
        result["component_volume_stats"] = {}

    # 物理体积换算
    if resolution:
        voxel_volume = float(resolution[0] * resolution[1] * resolution[2])
        result["physical_volume_nm3"] = total_voxels * voxel_volume
        result["voxel_volume_nm3"] = voxel_volume
        if len(sizes) > 0:
            result["per_component_volume_nm3"] = {
                "min": float(sizes.min() * voxel_volume),
                "max": float(sizes.max() * voxel_volume),
                "median": float(np.median(sizes) * voxel_volume),
            }

    logger.info(
        "Counted %d mitochondria (raw=%d, threshold=%.2f, shape=%s)",
        valid_count,
        num_features,
        threshold,
        shape,
    )
    return result


def main() -> None:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(description="Count mitochondria from prediction HDF5")
    parser.add_argument("--prediction", required=True, help="Prediction HDF5 file path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold")
    parser.add_argument(
        "--resolution",
        nargs=3,
        type=float,
        metavar=("Z", "Y", "X"),
        default=None,
        help="Voxel physical size in nm (z y x), enables physical volume output",
    )
    parser.add_argument("--output", help="Output JSON file path (optional)")

    args = parser.parse_args()

    resolution = tuple(args.resolution) if args.resolution else None
    result = count_mitochondria(args.prediction, args.threshold, resolution=resolution)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("Result written to %s", output_path)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
