"""分布绘图公共层：Agg 后端 PNG + CSV 写出。

供 mito_morphometry / synapse_mito_distance 的 CLI 复用。
Requires: matplotlib (dev dependency, installed via `uv sync`).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def plot_distribution(
    values: np.ndarray,
    title: str,
    xlabel: str,
    output_path: Path,
    log_x: bool = False,
) -> None:
    """绘制单指标分布直方图并保存 PNG。

    Args:
        values: 一维数值数组。
        title: 图标题。
        xlabel: x 轴标签。
        output_path: 输出 PNG 路径。
        log_x: 是否使用对数 x 轴。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]

    # 过滤非有限值（inf/nan）
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return
    n_excluded = len(values) - len(finite)

    if log_x:
        lo = max(float(np.min(finite)), 1.0)
        hi = float(np.max(finite))
        if hi <= lo:
            bins = np.histogram_bin_edges(finite, bins=25)
        else:
            bins = np.logspace(np.log10(lo), np.log10(hi), 25)
    else:
        bins = np.histogram_bin_edges(finite, bins=25)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(finite, bins=bins, color="steelblue", edgecolor="white", alpha=0.85)  # type: ignore[arg-type]
    title_suffix = f", excl. {n_excluded} inf/nan" if n_excluded else ""
    ax.set_title(f"{title} (n={len(finite)}{title_suffix})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    if log_x and hi > lo:
        ax.set_xscale("log")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_csv(
    path: Path,
    rows: list[tuple[str, int, float]],
    header: list[str] | None = None,
) -> None:
    """写出平表 CSV。

    Args:
        path: 输出文件路径。
        rows: (volume_id, instance_id, value) 三元组列表。
        header: 表头，默认 ["volume_id", "instance_id", "value"]。
    """
    if header is None:
        header = ["volume_id", "instance_id", "value"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
