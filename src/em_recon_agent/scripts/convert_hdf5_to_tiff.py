"""HDF5 → TIFF 转换脚本。

将 HDF5 文件中的 3D volume 导出为 TIFF stack。
用于 MitoNet (empanada) 等需要 TIFF 输入的工具。

输入: HDF5 文件 (含 3D dataset)
输出: TIFF stack (.tif), shape (Z, Y, X), dtype uint8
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


def _find_3d_dataset(f: h5py.File, preferred_key: str = "main") -> str:
    """在 HDF5 文件中查找 3D dataset 的 key。

    优先使用 preferred_key；若不存在，递归搜索第一个 3D dataset。

    Args:
        f: 打开的 HDF5 文件对象。
        preferred_key: 首选 dataset key。

    Returns:
        dataset key 路径。

    Raises:
        KeyError: 未找到任何 3D dataset。
    """
    if preferred_key in f:
        return preferred_key

    candidates: list[str] = []

    def _visit(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
            candidates.append(name)

    f.visititems(_visit)

    if not candidates:
        raise KeyError(
            f"No 3D dataset found. Available keys: {list(f.keys())}"
        )

    # 优先选择包含 'raw' 的 key（EM 数据惯例）
    for c in candidates:
        if "raw" in c.lower():
            logger.info("Auto-detected 3D dataset key: '%s'", c)
            return c

    logger.info("Auto-detected 3D dataset key: '%s'", candidates[0])
    return candidates[0]


def convert_hdf5_to_tiff(
    h5_path: Path,
    output_path: Path,
    key: str = "main",
) -> Path:
    """将 HDF5 volume 转为 TIFF stack。

    Args:
        h5_path: 输入 HDF5 文件路径。
        output_path: 输出 TIFF 文件路径。
        key: HDF5 dataset key，默认 "main"。若不存在则自动探测。

    Returns:
        输出文件路径。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(str(h5_path), "r") as f:  # type: ignore[arg-type]
        resolved_key = _find_3d_dataset(f, key)
        volume: np.ndarray = np.asarray(f[resolved_key][()])  # type: ignore[index]

    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got {volume.ndim}D with shape {volume.shape}")

    # 确保 uint8 输出
    if volume.dtype != np.uint8:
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

    tifffile.imwrite(str(output_path), volume)
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved %s → %s (%.1f MB)", volume.shape, output_path, file_size_mb)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="HDF5 → TIFF 转换")
    parser.add_argument("--data-dir", type=Path, required=True, help="HDF5 文件目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="TIFF 输出目录")
    parser.add_argument(
        "--key", default="main",
        help="HDF5 dataset key (supports nested paths like 'volumes/raw')",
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

    h5_files = sorted(data_dir.glob("*.h5")) + sorted(data_dir.glob("*.hdf"))
    if not h5_files:
        logger.warning("No HDF5 files (.h5/.hdf) found in %s", data_dir)
        sys.exit(1)

    for h5_file in h5_files:
        tiff_name = h5_file.stem + ".tif"
        convert_hdf5_to_tiff(h5_file, args.output_dir / tiff_name, key=args.key)

    logger.info("=== Conversion complete ===")


if __name__ == "__main__":
    main()
