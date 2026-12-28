"""数据格式检测：扫描目录判断数据格式类型。"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# 扩展名 → 格式映射（.nii.gz 双扩展名在 detect_data_format 中单独处理）
_EXT_FORMAT_MAP: dict[str, str] = {
    ".h5": "hdf5",
    ".hdf": "hdf5",
    ".hdf5": "hdf5",
    ".tif": "tiff_stack",
    ".tiff": "tiff_stack",
    ".png": "png_stack",
}


def detect_data_format(data_path: str | Path) -> str:
    """扫描目录检测数据格式。

    策略：统计各扩展名文件数，取最多的格式类型。

    Args:
        data_path: 数据目录路径。

    Returns:
        格式标识: "hdf5" | "nifti" | "tiff_stack" | "png_stack" | "unknown"
    """
    path = Path(data_path)
    if not path.is_dir():
        logger.warning("Data path is not a directory: %s", path)
        return "unknown"

    format_counts: dict[str, int] = {}
    for file in path.iterdir():
        if not file.is_file():
            continue
        # 处理 .nii.gz 双扩展名
        name = file.name.lower()
        if name.endswith(".nii.gz"):
            fmt: str | None = "nifti"
        else:
            ext = file.suffix.lower()
            fmt = _EXT_FORMAT_MAP.get(ext)

        if fmt:
            format_counts[fmt] = format_counts.get(fmt, 0) + 1

    if not format_counts:
        logger.warning("No recognized data files in: %s", path)
        return "unknown"

    detected = max(format_counts, key=format_counts.get)  # type: ignore[arg-type]
    logger.info(
        "Detected format '%s' in %s (counts: %s)",
        detected,
        path,
        format_counts,
    )
    return detected
