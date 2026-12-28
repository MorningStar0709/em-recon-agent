"""线粒体实例形态度量：体积、暴露面表面积、分布摘要。

纯函数模块，array 进 tuple/dict 出，零 IO。
约定：0 = 背景，正整数 = 实例 ID。返回 (ids, values) 保证稀疏 ID 不错位。

非目标：不接入 LangGraph presenter/graph（GT 实例 TIFF 与预测概率图 HDF5 输入域不同）。
未来挂接点：nodes/presenter.py L49-87。
"""

from __future__ import annotations

import numpy as np


def _nonzero_ids(labels: np.ndarray) -> np.ndarray:
    """返回 labels 中的实例 ID 列表（排除背景 0）。"""
    counts = np.bincount(labels.ravel())
    ids = np.nonzero(counts)[0]
    return ids[ids != 0]  # type: ignore[no-any-return]


def instance_volumes(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐实例体素体积。

    Args:
        labels: 整数标签体（0=背景，正整数=实例 ID）。

    Returns:
        (ids, volumes)：volumes[i] 为 ID=ids[i] 的体素数（int64）。
    """
    counts = np.bincount(labels.ravel())
    ids = np.nonzero(counts)[0]
    ids = ids[ids != 0]
    return ids, counts[ids]


def instance_surface_areas(
    labels: np.ndarray,
    resolution: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """逐实例暴露表面积（6 邻接暴露面计数法）。

    定义：实例体素与"非自身"（背景或其他实例）相邻的面即暴露面；
    体块边界面经 np.pad 计入暴露面。resolution=None 时单位为体素面数，
    提供 (dz, dy, dx) 时按轴加权换算物理面积。

    已知口径偏差：对曲面的阶梯近似使其系统性偏高约 +12%（vs marching cubes）。

    Args:
        labels: 整数标签体。
        resolution: (dz, dy, dx) 物理体素尺寸；None 时输出体素面数。

    Returns:
        (ids, areas)：areas[i] 为 ID=ids[i] 的暴露面积（float64）。
    """
    ids = _nonzero_ids(labels)
    if len(ids) == 0:
        return ids, np.array([], dtype=np.float64)

    if resolution is None:
        weights = (1.0, 1.0, 1.0)
    else:
        dz, dy, dx = resolution
        weights = (dy * dx, dz * dx, dz * dy)

    padded = np.pad(labels, 1)
    max_id = int(padded.max())
    if max_id > 10_000_000:
        raise ValueError(
            f"max label ID {max_id} too large for dense bincount; "
            "use compact ID mapping or check input data"
        )
    areas = np.zeros(max_id + 1, dtype=np.float64)

    for axis in range(3):
        sl_low = [slice(None)] * 3
        sl_high = [slice(None)] * 3
        sl_low[axis] = slice(0, -1)
        sl_high[axis] = slice(1, None)
        side_a = padded[tuple(sl_low)]
        side_b = padded[tuple(sl_high)]
        boundary = side_a != side_b
        sel_a = boundary & (side_a > 0)
        sel_b = boundary & (side_b > 0)
        face_count = np.bincount(side_a[sel_a].ravel(), minlength=max_id + 1)
        face_count += np.bincount(side_b[sel_b].ravel(), minlength=max_id + 1)
        areas += weights[axis] * face_count

    return ids, areas[ids]


def distribution_summary(values: np.ndarray) -> dict:
    """分布统计摘要（schema 对齐 count_mitochondria.py 的 component_volume_stats）。

    Args:
        values: 一维数值数组（可含 inf/nan，会被过滤）。

    Returns:
        统计字典（count/min/max/median/mean/std/p25/p75/p95/histogram_bins），
        空数组时返回空 dict。含 inf/nan 时额外返回 inf_count。
    """
    if len(values) == 0:
        return {}
    v = np.asarray(values, dtype=np.float64)
    finite = v[np.isfinite(v)]
    inf_count = int(len(v) - len(finite))
    if len(finite) == 0:
        return {"count": int(len(v)), "inf_count": inf_count}
    result: dict = {
        "count": int(len(v)),
        "min": round(float(finite.min()), 3),
        "max": round(float(finite.max()), 3),
        "median": round(float(np.median(finite)), 3),
        "mean": round(float(finite.mean()), 3),
        "std": round(float(finite.std()), 3),
        "p25": round(float(np.percentile(finite, 25)), 3),
        "p75": round(float(np.percentile(finite, 75)), 3),
        "p95": round(float(np.percentile(finite, 95)), 3),
        "histogram_bins": np.histogram(finite, bins=10)[0].tolist(),
    }
    if inf_count > 0:
        result["inf_count"] = inf_count
    return result
