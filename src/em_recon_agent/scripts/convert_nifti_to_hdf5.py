"""NIfTI → HDF5 转换脚本。

将 NIfTI 文件转为 PyTC/SegNeuron 兼容的 HDF5 格式。

输入: NIfTI 文件 (.nii.gz / .nii)
输出: HDF5 文件 (.h5), key="main", gzip 压缩
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)


def convert_nifti_to_hdf5(
    nii_path: Path,
    output_path: Path,
    key: str = "main",
) -> Path:
    """将 NIfTI 文件转为 HDF5。

    Args:
        nii_path: 输入 NIfTI 文件路径。
        output_path: 输出 HDF5 文件路径。
        key: HDF5 dataset key。

    Returns:
        输出文件路径。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img = nib.load(str(nii_path))
    volume = np.asanyarray(img.dataobj)  # type: ignore[attr-defined]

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

    with h5py.File(str(output_path), "w") as f:
        f.create_dataset(key, data=volume, compression="gzip")

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved %s → %s (%.1f MB)", volume.shape, output_path, file_size_mb)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="NIfTI → HDF5 转换")
    parser.add_argument("--data-dir", type=Path, required=True, help="NIfTI 文件目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="HDF5 输出目录")
    parser.add_argument("--key", default="main", help="HDF5 dataset key")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    data_dir = args.data_dir
    if not data_dir.is_dir():
        logger.error("Data directory not found: %s", data_dir)
        sys.exit(1)

    nii_files = sorted(data_dir.glob("*.nii.gz")) + sorted(data_dir.glob("*.nii"))
    if not nii_files:
        logger.warning("No NIfTI files (.nii.gz or .nii) found in %s", data_dir)
        sys.exit(1)

    for nii_file in nii_files:
        # 处理 .nii.gz 和 .nii 两种扩展名
        name = nii_file.name
        if name.endswith(".nii.gz"):
            h5_name = name[: -len(".nii.gz")] + ".h5"
        else:
            h5_name = nii_file.stem + ".h5"
        convert_nifti_to_hdf5(nii_file, args.output_dir / h5_name, key=args.key)

    logger.info("=== Conversion complete ===")


if __name__ == "__main__":
    main()
