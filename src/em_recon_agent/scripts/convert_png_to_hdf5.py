"""Lucchi++ PNG → HDF5 转换脚本。

将 Lucchi++ 数据集的 PNG 切片拼接为 3D volume，写入 PyTC 兼容的 HDF5 文件。

输入: PNG 切片目录 (Train_In, Train_Out, Test_In, Test_Out)
输出: 4 个 HDF5 文件 (train_im.h5, train_mito.h5, test_im.h5, test_mito.h5)

PyTC 数据格式要求：
  - 单通道灰度, uint8 [0, 255], shape (Z, Y, X)
  - 标签为语义二值 (0=背景, 1=前景)
  - HDF5 key: "main", gzip 压缩
  - 双文件结构: image 和 label 分开
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Lucchi++ 数据目录名
_SPLIT_DIRS = {
    "train_im": "Train_In",
    "train_label": "Train_Out",
    "test_im": "Test_In",
    "test_label": "Test_Out",
}

# 输出 HDF5 文件名
_OUTPUT_FILES = {
    "train_im": "train_im.h5",
    "train_label": "train_mito.h5",
    "test_im": "test_im.h5",
    "test_label": "test_mito.h5",
}


def _natural_sort_key(path: Path) -> list[int]:
    """自然排序 key：将文件名中的数字提取为 int 列表，实现 1,2,10 而非 1,10,2 排序。"""
    parts = re.split(r"(\d+)", path.stem)
    return [int(p) if p.isdigit() else 0 for p in parts]


def _load_png_stack(png_dir: Path) -> np.ndarray:
    """加载目录下所有 PNG，按自然排序排列，拼接为 3D volume。

    Args:
        png_dir: PNG 文件所在目录。

    Returns:
        3D numpy array, shape (Z, Y, X), dtype uint8。
        RGB 图像自动转灰度。
    """
    png_files = sorted(png_dir.glob("*.png"), key=_natural_sort_key)
    if not png_files:
        raise FileNotFoundError(f"No PNG files found in {png_dir}")

    logger.info("Loading %d PNGs from %s", len(png_files), png_dir)

    slices = []
    for png_path in png_files:
        with Image.open(png_path) as img:
            # RGB/RGBA/P → 灰度
            if img.mode != "L":
                img = img.convert("L")  # type: ignore[assignment]
            slices.append(np.array(img))

    volume = np.stack(slices, axis=0)  # (Z, Y, X)
    logger.info("Volume shape: %s, dtype: %s", volume.shape, volume.dtype)
    return volume


def _binarize_label(label: np.ndarray) -> np.ndarray:
    """将实例标签二值化为语义标签 (0=背景, 1=前景)。"""
    unique_vals = np.unique(label)
    if set(unique_vals.tolist()).issubset({0, 1}):
        logger.info("Label already binary (values: %s)", unique_vals.tolist())
        return label
    logger.info("Binarizing label: %d unique values → 0/1", len(unique_vals))
    return (label > 0).astype(np.uint8)


def _save_hdf5(data: np.ndarray, output_path: Path, key: str = "main") -> None:
    """将 3D volume 写入 HDF5 文件。

    Args:
        data: 3D array, shape (Z, Y, X)。
        output_path: 输出 HDF5 文件路径。
        key: HDF5 dataset key，默认 "main"。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(str(output_path), "w") as f:  # type: ignore[arg-type]
        f.create_dataset(key, data=data, compression="gzip")
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved %s → %s (%.1f MB)", data.shape, output_path, file_size_mb)


def convert_lucchi_to_hdf5(
    data_root: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """将 Lucchi++ PNG 数据集转换为 PyTC 兼容的 HDF5 文件。

    Args:
        data_root: Lucchi++ 数据根目录 (包含 Train_In/Train_Out/Test_In/Test_Out)。
        output_dir: HDF5 输出目录。

    Returns:
        生成的文件路径字典 {split_name: output_path}。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Path] = {}

    # 处理图像 (Train_In → train_im.h5, Test_In → test_im.h5)
    for split_name in ("train_im", "test_im"):
        png_dir = data_root / _SPLIT_DIRS[split_name]
        volume = _load_png_stack(png_dir)
        out_path = output_dir / _OUTPUT_FILES[split_name]
        _save_hdf5(volume, out_path)
        results[split_name] = out_path

    # 处理标签 (Train_Out → train_mito.h5, Test_Out → test_mito.h5)
    for split_name in ("train_label", "test_label"):
        png_dir = data_root / _SPLIT_DIRS[split_name]
        volume = _load_png_stack(png_dir)
        volume = _binarize_label(volume)
        out_path = output_dir / _OUTPUT_FILES[split_name]
        _save_hdf5(volume, out_path)
        results[split_name] = out_path

    return results


def convert_generic_png_to_hdf5(
    png_dir: Path,
    output_path: Path,
    key: str = "main",
) -> Path:
    """通用 PNG 目录 → 单个 HDF5 文件。

    将目录下所有 PNG 按自然排序拼接为单个 3D volume，写入 HDF5。
    RGB/RGBA 图像自动转灰度。

    Args:
        png_dir: PNG 文件目录。
        output_path: 输出 HDF5 文件路径。
        key: HDF5 dataset key，默认 "main"。

    Returns:
        输出文件路径。
    """
    volume = _load_png_stack(png_dir)
    _save_hdf5(volume, output_path, key=key)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PNG → HDF5 转换",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="PNG 数据目录 (Lucchi++ 含 Train_In/Train_Out/Test_In/Test_Out，或通用 PNG 目录)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="HDF5 输出目录",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "lucchi", "generic"],
        default="auto",
        help="转换模式: auto=自动检测, lucchi=Lucchi++专用, generic=通用",
    )
    parser.add_argument(
        "--key",
        default="main",
        help="HDF5 dataset key (仅 generic 模式)",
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

    # auto 检测
    if args.mode == "auto":
        is_lucchi = any(
            (data_dir / d).is_dir() for d in ("Train_In", "Train_Out", "Test_In", "Test_Out")
        )
        mode = "lucchi" if is_lucchi else "generic"
    else:
        mode = args.mode

    if mode == "lucchi":
        results = convert_lucchi_to_hdf5(data_dir, args.output_dir)
        logger.info("=== Conversion complete ===")
        for name, path in results.items():
            logger.info("  %s → %s", name, path)
    else:
        result = convert_generic_png_to_hdf5(
            data_dir,
            args.output_dir / "volume.h5",
            key=args.key,
        )
        logger.info("=== Conversion complete ===")
        logger.info("  → %s", result)


if __name__ == "__main__":
    main()
