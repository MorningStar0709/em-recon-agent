"""结构审计聚合器：汇总连通域、拓扑性、不确定度为统一审计报告。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from em_recon_agent.scripts.count_mitochondria import count_mitochondria
from em_recon_agent.scripts.topology_check import check_topology
from em_recon_agent.scripts.uncertainty import compute_uncertainty

logger = logging.getLogger(__name__)


def _read_hdf5(path: Path) -> np.ndarray:
    """读取 HDF5 文件的第一个数据集。"""
    import h5py

    with h5py.File(str(path), "r") as f:
        keys = list(f.keys())
        if not keys:
            raise ValueError(f"Empty HDF5 file: {path}")
        dataset = f[keys[0]]
        if not isinstance(dataset, h5py.Dataset):
            raise ValueError(f"First key '{keys[0]}' is a group, not a dataset: {path}")
        data: np.ndarray = dataset[()]  # type: ignore[assignment]
    return data


def _safe_compute(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """执行单个审计子计算，异常降级为 error dict（不中断整体聚合）。"""
    try:
        return fn()
    except Exception as e:
        logger.warning("Structure audit sub-computation '%s' failed: %s", name, e)
        return {"error": f"{name} failed: {e}"}


def audit_structure(
    pred_path: str | Path,
    resolution: tuple[float, float, float] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """对分割预测结果做完整结构审计。

    Args:
        pred_path: 预测概率图 HDF5 路径。
        resolution: 体素物理尺寸 (z, y, x) nm，提供时输出物理体积。
        threshold: 二值化阈值。

    Returns:
        包含 connectivity / topology / uncertainty / metadata 四个子 dict 的审计报告。
    """
    path = Path(pred_path)
    if not path.is_file():
        return {"error": f"File not found: {path}"}

    try:
        data = _read_hdf5(path)
    except (OSError, ValueError) as e:
        return {"error": f"Failed to read {path}: {e}"}

    if data.size == 0:
        return {"error": f"Empty dataset (zero-size array) in {path}"}

    binary = data > threshold

    # 子计算各自降级保护：单项失败不影响其余指标聚合
    connectivity = _safe_compute(
        "connectivity",
        lambda: count_mitochondria(path, threshold=threshold, resolution=resolution, data=data),
    )
    topology = _safe_compute("topology", lambda: check_topology(binary))
    uncertainty = _safe_compute(
        "uncertainty", lambda: compute_uncertainty(data, threshold=threshold)
    )

    logger.info(
        "Structure audit: count=%s, anomaly=%s, low_conf=%s",
        connectivity.get("count", "?"),
        topology.get("topology_anomaly", "?"),
        uncertainty.get("low_confidence_ratio", "?"),
    )

    return {
        "connectivity": connectivity,
        "topology": topology,
        "uncertainty": uncertainty,
        "metadata": {
            "threshold": threshold,
            "resolution": resolution,
            "shape": list(data.shape),
            "source": str(path),
        },
    }
