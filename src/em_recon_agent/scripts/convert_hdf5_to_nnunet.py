"""HDF5 → nnUNet NIfTI 转换脚本。

将 Lucchi++ HDF5 数据转为 nnUNet v2 期望的目录结构与 NIfTI 格式。

输入: data/lucchi_pp_hdf5/{train_im,train_mito,test_im,test_mito}.h5
输出: nnUNet_raw/Dataset001_Mito/{imagesTr,labelsTr,imagesTs}/ + dataset.json

nnUNet 命名规范:
  - 图像: case_XXXX_0000.nii.gz  (_0000 = 通道 0)
  - 标签: case_XXXX.nii.gz       (无通道后缀)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import h5py
import nibabel as nib
import numpy as np

logger = logging.getLogger(__name__)

# HDF5 split → nnUNet 子目录 + case 前缀
_SPLIT_MAP: dict[str, dict[str, str]] = {
    "train_im": {"subdir": "imagesTr", "prefix": "lucchi_train"},
    "train_label": {"subdir": "labelsTr", "prefix": "lucchi_train"},
    "test_im": {"subdir": "imagesTs", "prefix": "lucchi_test"},
    "test_label": {"subdir": "labelsTs", "prefix": "lucchi_test"},
}

# HDF5 文件名
_HDF5_FILES: dict[str, str] = {
    "train_im": "train_im.h5",
    "train_label": "train_mito.h5",
    "test_im": "test_im.h5",
    "test_label": "test_mito.h5",
}


def _load_hdf5_volume(h5_path: Path, key: str = "main") -> np.ndarray:
    """从 HDF5 文件加载 3D volume。

    Args:
        h5_path: HDF5 文件路径。
        key: dataset key，默认 "main"。

    Returns:
        3D numpy array, shape (Z, Y, X)。
    """
    with h5py.File(str(h5_path), "r") as f:  # type: ignore[arg-type]
        if key not in f:
            raise KeyError(f"Key '{key}' not found in {h5_path}. Available: {list(f.keys())}")
        dataset = f[key]
        volume = dataset[()]  # type: ignore[union-attr,index]
    if volume.ndim != 3:  # type: ignore[union-attr]
        raise ValueError(
            f"Expected 3D volume (Z,Y,X), got {volume.ndim}D with shape {volume.shape}"  # type: ignore[union-attr]
        )
    logger.info("Loaded %s: shape=%s, dtype=%s", h5_path.name, volume.shape, volume.dtype)  # type: ignore[union-attr]
    return volume  # type: ignore[return-value]


def _save_nifti(volume: np.ndarray, output_path: Path) -> None:
    """将 3D volume 保存为 NIfTI 格式。

    使用单位 affine 矩阵（voxel spacing 可在 dataset.json 中指定）。

    Args:
        volume: 3D array, shape (Z, Y, X)。
        output_path: 输出 .nii.gz 文件路径。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # nibabel 期望 (X, Y, Z) 数据顺序（Fortran order）
    # 但 nnUNet 直接读取 numpy array 的 shape，不做转置
    # 为保持一致性，直接传入 (Z, Y, X) 并设置对应 affine
    img = nib.Nifti1Image(volume, affine=np.eye(4))
    nib.save(img, str(output_path))
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Saved %s → %s (%.1f MB)", volume.shape, output_path, file_size_mb)


def _generate_dataset_json(
    output_dir: Path,
    train_cases: list[str],
    test_cases: list[str],
    labels: dict[str, int] | None = None,
) -> dict[str, Any]:
    """生成 nnUNet dataset.json。

    Args:
        output_dir: Dataset 根目录 (如 Dataset001_Mito)。
        train_cases: 训练 case 名称列表 (不含后缀)。
        test_cases: 测试 case 名称列表。
        labels: 标签映射，默认 {"background": 0, "mitochondria": 1}。

    Returns:
        dataset.json 内容字典。
    """
    if labels is None:
        labels = {"background": 0, "mitochondria": 1}

    dataset_json: dict[str, Any] = {
        "channel_names": {"0": "electron_microscopy"},
        "labels": labels,
        "numTraining": len(train_cases),
        "numTest": len(test_cases),
        "file_ending": ".nii.gz",
        "training": [
            {"image": f"./imagesTr/{c}_0000.nii.gz", "label": f"./labelsTr/{c}.nii.gz"}
            for c in train_cases
        ],
        "test": [{"image": f"./imagesTs/{c}_0000.nii.gz"} for c in test_cases],
    }

    json_path = output_dir / "dataset.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2, ensure_ascii=False)
    logger.info("Generated dataset.json at %s", json_path)

    return dataset_json


def convert_hdf5_to_nnunet(
    data_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """将 Lucchi++ HDF5 数据转换为 nnUNet 格式。

    Args:
        data_dir: HDF5 数据目录 (含 train_im.h5, train_mito.h5 等)。
        output_dir: nnUNet 数据集输出目录 (如 Dataset001_Mito)。

    Returns:
        转换结果摘要 dict。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train_cases: list[str] = []
    test_cases: list[str] = []

    # 按 (split_pair, case_index) 处理：image + label 共享同一 case 编号
    pairs = [
        ("train_im", "train_label"),
        ("test_im", "test_label"),
    ]

    for im_split, label_split in pairs:
        is_train = "train" in im_split
        cases_list = train_cases if is_train else test_cases
        case_idx = len(cases_list)
        prefix = _SPLIT_MAP[im_split]["prefix"]
        case_name = f"{prefix}_{case_idx:04d}"

        # 处理图像
        im_h5 = data_dir / _HDF5_FILES[im_split]
        if not im_h5.is_file():
            logger.warning("HDF5 file not found: %s, skipping", im_h5)
            continue
        volume = _load_hdf5_volume(im_h5)
        nifti_path = output_dir / _SPLIT_MAP[im_split]["subdir"] / f"{case_name}_0000.nii.gz"
        _save_nifti(volume, nifti_path)

        # 处理标签
        label_h5 = data_dir / _HDF5_FILES[label_split]
        if not label_h5.is_file():
            logger.warning("Label HDF5 not found: %s, skipping case %s", label_h5, case_name)
            continue
        volume = _load_hdf5_volume(label_h5)
        unique_vals = np.unique(volume)
        if not set(unique_vals.tolist()).issubset({0, 1}):
            logger.info("Binarizing label: unique=%s → 0/1", unique_vals.tolist())
            volume = (volume > 0).astype(np.uint8)
        nifti_path = output_dir / _SPLIT_MAP[label_split]["subdir"] / f"{case_name}.nii.gz"
        _save_nifti(volume, nifti_path)

        # image + label 都存在时才加入 case 列表
        cases_list.append(case_name)

    # 生成 dataset.json
    dataset_json = _generate_dataset_json(output_dir, train_cases, test_cases)

    return {
        "train_cases": train_cases,
        "test_cases": test_cases,
        "dataset_json": dataset_json,
        "output_dir": str(output_dir),
    }


def convert_generic_hdf5_to_nifti(
    data_dir: Path,
    output_dir: Path,
) -> list[Path]:
    """通用 HDF5 目录 → NIfTI 文件列表。

    将目录下每个 .h5 文件转为一个 .nii.gz 文件，不生成 dataset.json。

    Args:
        data_dir: HDF5 文件目录。
        output_dir: NIfTI 输出目录。

    Returns:
        生成的 NIfTI 文件路径列表。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[Path] = []
    for h5_file in sorted(data_dir.glob("*.h5")):
        volume = _load_hdf5_volume(h5_file)
        nifti_name = h5_file.stem + ".nii.gz"
        nifti_path = output_dir / nifti_name
        _save_nifti(volume, nifti_path)
        results.append(nifti_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HDF5 → NIfTI 转换",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="HDF5 数据目录 (含 train_im.h5 等，或任意 .h5 文件)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="NIfTI 输出目录 (nnUNet 数据集目录或通用目录)",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "lucchi", "generic"],
        default="auto",
        help="转换模式: auto=自动检测, lucchi=Lucchi++专用(含dataset.json), generic=通用",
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

    # auto 检测：检查是否为 Lucchi++ 结构 (含 train_im.h5 等)
    if args.mode == "auto":
        is_lucchi = (data_dir / "train_im.h5").is_file() or (data_dir / "test_im.h5").is_file()
        mode = "lucchi" if is_lucchi else "generic"
    else:
        mode = args.mode

    if mode == "lucchi":
        result = convert_hdf5_to_nnunet(data_dir, args.output_dir)
        logger.info("=== Conversion complete ===")
        logger.info("  Train cases: %s", result["train_cases"])
        logger.info("  Test cases:  %s", result["test_cases"])
        logger.info("  Output dir:  %s", result["output_dir"])
    else:
        results = convert_generic_hdf5_to_nifti(data_dir, args.output_dir)
        logger.info("=== Conversion complete ===")
        for p in results:
            logger.info("  → %s", p)


if __name__ == "__main__":
    main()
