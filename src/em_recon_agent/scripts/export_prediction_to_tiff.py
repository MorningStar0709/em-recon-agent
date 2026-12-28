"""预测概率图 → uint16 TIFF 导出。

将 float32 概率图 [0, 1] 缩放为 uint16 [0, 65535] 保存为 TIFF stack。
适合在 Fiji/ImageJ 等软件中查看和进一步分析。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np
import tifffile

logger = logging.getLogger(__name__)


def export_prediction_to_tiff(
    h5_path: Path,
    output_path: Path,
    key: str = "main",
    dtype: str = "uint16",
) -> Path:
    """将概率图 HDF5 导出为 TIFF。

    Args:
        h5_path: 预测 HDF5 文件路径。
        output_path: 输出 TIFF 路径。
        key: HDF5 dataset key。
        dtype: 输出类型 "uint8" 或 "uint16"。

    Returns:
        输出文件路径。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(h5_path), "r") as f:
        data: np.ndarray = f[key][()]  # type: ignore[assignment,index]

    logger.info(
        "Input: shape=%s, dtype=%s, range=[%.4f, %.4f]",
        data.shape, data.dtype, data.min(), data.max(),
    )

    if dtype == "uint16":
        target: type[np.generic] = np.uint16
        max_val = 65535
    elif dtype == "uint8":
        target = np.uint8
        max_val = 255
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

    # 裁剪到 [0, 1] 范围，然后缩放
    data = np.clip(data, 0.0, 1.0)
    result = (data * max_val + 0.5).astype(target)

    tifffile.imwrite(str(output_path), result)
    file_size_mb = output_path.stat().st_size / (1024 * 1024)

    logger.info(
        "Exported: %s → %s (shape=%s, dtype=%s, %.1f MB)",
        h5_path.name, output_path.name, result.shape, result.dtype, file_size_mb,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="预测概率图 → uint16 TIFF")
    parser.add_argument("--prediction", required=True, help="预测 HDF5 文件路径")
    parser.add_argument("--output", help="输出 TIFF 路径（默认同名 .tif）")
    parser.add_argument("--key", default="main", help="HDF5 dataset key")
    parser.add_argument("--dtype", choices=["uint8", "uint16"], default="uint16", help="输出类型")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    h5_path = Path(args.prediction)
    if not h5_path.is_file():
        logger.error("File not found: %s", h5_path)
        raise SystemExit(1)

    output_path = Path(args.output) if args.output else h5_path.with_suffix(".tif")

    export_prediction_to_tiff(h5_path, output_path, key=args.key, dtype=args.dtype)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
