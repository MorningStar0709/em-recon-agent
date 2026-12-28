"""模型不确定度计算：从概率图计算 predictive entropy 与低置信区域统计。"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation  # type: ignore[import-untyped]

# 低置信区间：概率落在 (0.3, 0.7) 之间的体素视为模糊
_LOW_CONF_LO = 0.3
_LOW_CONF_HI = 0.7


def compute_uncertainty(prob_volume: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """从概率图计算 predictive entropy 和不确定度统计。

    Args:
        prob_volume: float 概率图，值域 [0, 1]。
        threshold: 二值化阈值（用于边界不确定度计算）。

    Returns:
        entropy 统计 + 低置信区域占比 + 边界不确定度 + 人类可读解释。
    """
    if prob_volume.size == 0:
        return {
            "mean_entropy": 0.0,
            "max_entropy": 0.0,
            "p95_entropy": 0.0,
            "low_confidence_ratio": 0.0,
            "boundary_uncertainty": 0.0,
            "interpretation": "Empty volume",
        }

    eps = 1e-7
    # float32 足够精度（结果保留 4 位），大体积下显著降低内存峰值
    p = np.clip(prob_volume.astype(np.float32), eps, 1 - eps)
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))

    # 低置信区域占比
    low_conf_mask = (prob_volume > _LOW_CONF_LO) & (prob_volume < _LOW_CONF_HI)
    low_conf_ratio = float(low_conf_mask.sum() / prob_volume.size)

    # 边界不确定度：分割边界附近的低置信体素占比
    binary = prob_volume > threshold
    boundary = binary_dilation(binary, iterations=2) & ~binary
    boundary_uncertainty = float((low_conf_mask & boundary).sum() / max(boundary.sum(), 1))

    return {
        "mean_entropy": round(float(entropy.mean()), 4),
        "max_entropy": round(float(entropy.max()), 4),
        "p95_entropy": round(float(np.percentile(entropy, 95)), 4),
        "low_confidence_ratio": round(low_conf_ratio, 4),
        "boundary_uncertainty": round(boundary_uncertainty, 4),
        "interpretation": _interpret_uncertainty(low_conf_ratio, boundary_uncertainty),
    }


def _interpret_uncertainty(low_conf: float, boundary_unc: float) -> str:
    """将不确定度指标翻译为人类可读结论。"""
    if low_conf > 0.15:
        return "High uncertainty: >15% voxels in ambiguous range"
    if boundary_unc > 0.5:
        return "Boundary uncertainty: model unsure at segmentation edges"
    return "Low uncertainty: model confident in predictions"
