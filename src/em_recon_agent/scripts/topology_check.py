"""拓扑性检查：3D 二值体积的 Euler 特征数与 genus 估算。

线粒体通常为实心结构（genus=0）。高 genus 提示过度合并或分割异常。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from scipy import ndimage  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# 大体积下采样阈值（防 OOM）
_MAX_VOXELS_FULL = 100_000_000
# 逐分量 genus 统计的最大分量数（按体积降序取 top-K，防大量噪声分量导致 O(N×V) 退化）
_MAX_COMPONENTS_FOR_GENUS = 100


def check_topology(binary_volume: np.ndarray, min_size: int = 0) -> dict[str, Any]:
    """计算 3D 二值体积的拓扑指标。

    Args:
        binary_volume: 3D 二值 numpy 数组。
        min_size: 参与 genus 统计的最小分量体素数
            （0 = 自动 max(10, 体积//1M)，与 count_mitochondria 口径一致）。

    Returns:
        包含 euler_characteristic / num_components / genus 统计 / 异常标志的字典。
    """
    # 延迟导入（对齐项目惯例：重依赖局部化，避免图导入硬依赖）
    from skimage.measure import euler_number  # type: ignore[import-untyped]

    volume = np.asarray(binary_volume, dtype=bool)
    downsampled = False
    if volume.size > _MAX_VOXELS_FULL:
        volume = volume[::2, ::2, ::2]
        downsampled = True
        logger.info("Volume downsampled for topology check: %s", volume.shape)

    if volume.size == 0 or not volume.any():
        return {
            "euler_characteristic": 0,
            "num_components": 0,
            "mean_genus": 0.0,
            "max_genus": 0,
            "topology_anomaly": False,
            "anomaly_reason": "",
            "downsampled": downsampled,
        }

    # 整体 3D Euler 特征数（connectivity=3 即 26 邻域）
    euler = int(euler_number(volume, connectivity=3))

    # 26 邻域标记，与 euler_number(connectivity=3) 的拓扑口径对齐
    structure = np.ones((3, 3, 3), dtype=int)
    labeled, n_components = ndimage.label(volume, structure=structure)

    if not min_size:
        min_size = max(10, volume.size // 1_000_000)
    sizes = ndimage.sum(volume, labeled, range(1, n_components + 1))
    valid_ids = [i + 1 for i, s in enumerate(sizes) if s >= min_size]
    # top-K：按体积降序，大量分量时限制统计规模
    valid_ids.sort(key=lambda i: sizes[i - 1], reverse=True)
    valid_ids = valid_ids[:_MAX_COMPONENTS_FOR_GENUS]

    # 逐连通分量 genus 估算: g = (2 - χ) / 2（实心球 χ=1 → g=0；环面 χ=0 → g=1）
    # 仅在包围盒（外扩 1 体素缓解边界效应）内计算，避免 O(N×V) 全数组扫描
    slices = ndimage.find_objects(labeled)
    genus_list: list[int] = []
    for i in valid_ids:
        sl = slices[i - 1]
        padded = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(sl, volume.shape, strict=True)
        )
        comp = labeled[padded] == i
        e = int(euler_number(comp, connectivity=3))
        genus_list.append(max(0, (2 - e) // 2))

    mean_genus = float(np.mean(genus_list)) if genus_list else 0.0
    anomaly = mean_genus > 1.0  # 线粒体通常 genus=0

    return {
        "euler_characteristic": euler,
        "num_components": int(n_components),
        "mean_genus": round(mean_genus, 2),
        "max_genus": int(max(genus_list)) if genus_list else 0,
        "topology_anomaly": anomaly,
        "anomaly_reason": "High genus suggests over-merging" if anomaly else "",
        "downsampled": downsampled,
    }
