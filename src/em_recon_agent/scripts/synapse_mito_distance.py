"""突触-线粒体最近表面距离计算。

算法：distance_transform_edt(~mito_mask) 每体块一次，突触体素点采样
+ np.minimum.at 分组取 min（替代 ndimage.minimum，实测 100 倍加速）。
min 数学上必在面向目标的边界体素取得，无需显式提取表面。

已知口径偏差：EDT 为体素中心距，相对真实表面距存在约 ±1 体素偏移。

非目标：不接入 LangGraph presenter/graph。
"""

from __future__ import annotations

import numpy as np


def _nonzero_ids(labels: np.ndarray) -> np.ndarray:
    """返回 labels 中的实例 ID 列表（排除背景 0）。"""
    counts = np.bincount(labels.ravel())
    ids = np.nonzero(counts)[0]
    return ids[ids != 0]  # type: ignore[no-any-return]


def nearest_surface_distances(
    synapse_labels: np.ndarray,
    mito_labels: np.ndarray,
    resolution: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """逐突触实例到最近线粒体的表面距离（EDT 最近体素对近似）。

    Args:
        synapse_labels: 突触实例标签体（0=背景）。
        mito_labels: 线粒体实例标签体（0=背景）。
        resolution: (dz, dy, dx) 物理体素尺寸；None 时输出体素单位。

    Returns:
        (ids, distances, zero_count)：distances[i] 为 ID=ids[i] 的最近距离（float64，
        体块内无线粒体时为 inf）；zero_count 为距离=0（重叠/接触）的实例数。
    """
    from scipy import ndimage  # type: ignore[import-untyped]

    syn_ids = _nonzero_ids(synapse_labels)
    if len(syn_ids) == 0:
        return syn_ids, np.array([], dtype=np.float64), 0

    mito_mask = mito_labels > 0
    if not mito_mask.any():
        return syn_ids, np.full(len(syn_ids), np.inf), 0

    sampling: float | tuple[float, float, float] = resolution if resolution is not None else 1.0
    dist = ndimage.distance_transform_edt(~mito_mask, sampling=sampling)

    sel = synapse_labels > 0
    d = dist[sel]
    lbl = synapse_labels[sel]
    max_syn_id = int(syn_ids.max())
    if max_syn_id > 10_000_000:
        raise ValueError(
            f"max synapse label ID {max_syn_id} too large for dense minimum.at; "
            "use compact ID mapping or check input data"
        )
    mins = np.full(max_syn_id + 1, np.inf, dtype=np.float64)
    np.minimum.at(mins, lbl, d)
    del dist

    distances = mins[syn_ids]
    zero_count = int((distances == 0).sum())
    return syn_ids, distances, zero_count
