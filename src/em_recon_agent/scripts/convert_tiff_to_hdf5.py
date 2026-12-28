"""TIFF → HDF5 转换脚本。

将 TIFF stack 转为 PyTC/SegNeuron 兼容的 HDF5 格式。

输入: TIFF 文件 (.tif/.tiff), 3D stack (Z, Y, X)
输出: HDF5 文件 (.h5), key="main", gzip 压缩
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import tifffile

logger = logging.getLogger(__name__)


def convert_tiff_to_hdf5(
    tiff_path: Path,
    output_path: Path,
    key: str = "main",
    binarize: bool = False,
) -> Path:
    """将 TIFF stack 转为 HDF5。

    Args:
        tiff_path: 输入 TIFF 文件路径。
        output_path: 输出 HDF5 文件路径。
        key: HDF5 dataset key。
        binarize: 若为 True，将非零值映射为 1（实例标签→语义标签）。

    Returns:
        输出文件路径。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    volume = tifffile.imread(str(tiff_path))
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.ndim}D with shape {volume.shape}")

    if binarize:
        # 实例标签 → 二值语义标签 (0/1)
        n_instances = len(np.unique(volume)) - (1 if 0 in volume else 0)
        logger.info("Binarize: %d instances → 0/1 semantic label", n_instances)
        volume = (volume > 0).astype(np.uint8)
    elif volume.dtype != np.uint8:
        vmin, vmax = volume.min(), volume.max()
        if vmin < 0 or vmax > 255:
            logger.warning(
                "Data range [%s, %s] exceeds uint8 [0, 255], "
                "values will be truncated. Consider manual normalization.",
                vmin,
                vmax,
            )
        logger.info("Converting dtype %s → uint8", volume.dtype)
        volume = volume.astype(np.uint8)

    with h5py.File(str(output_path), "w") as f:
        f.create_dataset(key, data=volume, compression="gzip")

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved %s → %s (%.1f MB)", volume.shape, output_path, file_size_mb)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="TIFF → HDF5 转换")
    parser.add_argument("--data-dir", type=Path, required=True, help="TIFF 文件目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="HDF5 输出目录")
    parser.add_argument("--key", default="main", help="HDF5 dataset key")
    parser.add_argument(
        "--binarize", action="store_true",
        help="将非零值映射为 1（实例标签→二值语义标签）",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    data_dir = args.data_dir
    if not data_dir.is_dir():
        logger.error("Data directory not found: %s", data_dir)
        sys.exit(1)

    for ext in ("*.tif", "*.tiff"):
        for tiff_file in sorted(data_dir.glob(ext)):
            h5_name = tiff_file.stem + ".h5"
            convert_tiff_to_hdf5(
                tiff_file, args.output_dir / h5_name, key=args.key, binarize=args.binarize
            )

    logger.info("=== Conversion complete ===")


if __name__ == "__main__":
    main()
