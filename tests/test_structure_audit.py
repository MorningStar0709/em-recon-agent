"""结构审计模块测试：连通域分布、物理体积、拓扑性、不确定度、聚合器。"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from em_recon_agent.scripts.count_mitochondria import count_mitochondria
from em_recon_agent.scripts.structure_auditor import audit_structure
from em_recon_agent.scripts.topology_check import check_topology
from em_recon_agent.scripts.uncertainty import compute_uncertainty


def _write_h5(path: Path, data: np.ndarray) -> None:
    with h5py.File(str(path), "w") as f:
        f.create_dataset("main", data=data)


def _make_prob_map() -> np.ndarray:
    """构造已知结构的概率图：3 个高概率连通区域 (64/27/8 体素)。"""
    rng = np.random.default_rng(42)
    data = rng.uniform(0.0, 0.2, size=(32, 32, 32)).astype(np.float32)
    data[4:8, 4:8, 4:8] = 0.9  # 64 voxels
    data[16:19, 16:19, 16:19] = 0.85  # 27 voxels
    data[24:26, 24:26, 24:26] = 0.8  # 8 voxels
    return data


def _make_sphere() -> np.ndarray:
    z, y, x = np.ogrid[:32, :32, :32]
    return (z - 16) ** 2 + (y - 16) ** 2 + (x - 16) ** 2 <= 8**2


def _make_torus() -> np.ndarray:
    zz, yy, xx = np.ogrid[:32, :32, :32]
    big_r, tube_r = 10, 4
    return (np.sqrt((zz - 16) ** 2 + (yy - 16) ** 2) - big_r) ** 2 + (xx - 16) ** 2 <= tube_r**2


class TestComponentVolumeStats:
    """连通域分布统计。"""

    def test_component_volume_stats(self, tmp_path: Path) -> None:
        pred = tmp_path / "pred.h5"
        _write_h5(pred, _make_prob_map())

        result = count_mitochondria(pred)

        stats = result["component_volume_stats"]
        for key in ("min", "max", "median", "mean", "std", "p25", "p75", "p95"):
            assert key in stats, f"missing key: {key}"
        # 统计口径与 count 一致：8 体素噪声块被 min_size(=10) 过滤，仅剩 64/27
        assert stats["min"] == 27
        assert stats["max"] == 64
        assert stats["median"] == 45  # int(np.median([27, 64])) = int(45.5)
        assert stats["p25"] <= stats["median"] <= stats["p75"]
        assert stats["p95"] >= stats["p75"]
        assert sum(stats["histogram_bins"]) == 2  # 2 个有效连通域

    def test_empty_prediction_gives_empty_stats(self, tmp_path: Path) -> None:
        pred = tmp_path / "pred.h5"
        _write_h5(pred, np.zeros((16, 16, 16), dtype=np.float32))

        result = count_mitochondria(pred)

        assert result["count"] == 0
        assert result["component_volume_stats"] == {}

    def test_zero_size_dataset_returns_error(self, tmp_path: Path) -> None:
        """病态输入防护：零尺寸数据集返回 error dict 而非抛异常。"""
        pred = tmp_path / "empty.h5"
        _write_h5(pred, np.zeros((0,), dtype=np.float32))

        result = count_mitochondria(pred)
        assert "error" in result
        assert result["count"] == 0

        audit = audit_structure(pred)
        assert "error" in audit


class TestPhysicalVolume:
    """物理体积换算。"""

    def test_physical_volume(self, tmp_path: Path) -> None:
        pred = tmp_path / "pred.h5"
        _write_h5(pred, _make_prob_map())

        result = count_mitochondria(pred, resolution=(5.0, 5.0, 5.0))

        positive_voxels = 64 + 27 + 8
        assert result["voxel_volume_nm3"] == 125.0
        assert result["physical_volume_nm3"] == positive_voxels * 125.0
        per_comp = result["per_component_volume_nm3"]
        # 分量统计与 count 口径一致（8 体素噪声块已过滤）
        assert per_comp["min"] == 27 * 125.0
        assert per_comp["max"] == 64 * 125.0
        assert per_comp["median"] == 45.5 * 125.0

    def test_no_resolution_skips_physical_volume(self, tmp_path: Path) -> None:
        pred = tmp_path / "pred.h5"
        _write_h5(pred, _make_prob_map())

        result = count_mitochondria(pred)

        assert "physical_volume_nm3" not in result
        assert "per_component_volume_nm3" not in result


class TestTopology:
    """拓扑性检查。

    实测值（skimage euler_number, connectivity=3）：
    - 实心球 euler=1 (3D 实心球 χ=1)
    - 环面 euler=0
    """

    def test_sphere_genus_zero(self) -> None:
        result = check_topology(_make_sphere())
        assert result["euler_characteristic"] == 1
        assert result["num_components"] == 1
        assert result["mean_genus"] == 0.0
        assert result["max_genus"] == 0
        assert result["topology_anomaly"] is False

    def test_torus_genus_one(self) -> None:
        result = check_topology(_make_torus())
        assert result["euler_characteristic"] == 0
        assert result["num_components"] == 1
        assert result["max_genus"] == 1
        # genus=1 未超过异常阈值 (>1)
        assert result["topology_anomaly"] is False

    def test_two_components(self) -> None:
        volume = _make_sphere()
        volume[4:8, 4:8, 24:28] = True  # 第二个分离块
        result = check_topology(volume)
        assert result["num_components"] == 2
        assert result["euler_characteristic"] == 2

    def test_empty_volume(self) -> None:
        result = check_topology(np.zeros((16, 16, 16), dtype=bool))
        assert result["num_components"] == 0
        assert result["topology_anomaly"] is False

    def test_noise_components_filtered_from_genus(self) -> None:
        """小于 min_size 的噪声分量不参与 genus 统计（但计入 num_components）。"""
        volume = _make_sphere()
        volume[0, 0, 0] = True  # 1 体素噪声点
        result = check_topology(volume)
        assert result["num_components"] == 2  # raw 口径
        assert result["mean_genus"] == 0.0  # genus 仅统计球（噪声被过滤）

    def test_zero_size_volume_no_crash(self) -> None:
        result = check_topology(np.zeros((0, 0, 0), dtype=bool))
        assert result["num_components"] == 0

    def test_uncertainty_zero_size_no_crash(self) -> None:
        result = compute_uncertainty(np.zeros((0,), dtype=np.float32))
        assert result["interpretation"] == "Empty volume"


class TestUncertainty:
    """模型不确定度计算。"""

    def test_max_entropy_at_half_probability(self) -> None:
        prob = np.full((16, 16, 16), 0.5, dtype=np.float32)
        result = compute_uncertainty(prob)
        assert result["mean_entropy"] == pytest.approx(0.6931, abs=1e-3)
        assert result["low_confidence_ratio"] == 1.0
        assert "High uncertainty" in result["interpretation"]

    def test_zero_entropy_at_extremes(self) -> None:
        for value in (0.0, 1.0):
            prob = np.full((16, 16, 16), value, dtype=np.float32)
            result = compute_uncertainty(prob)
            assert result["mean_entropy"] == pytest.approx(0.0, abs=1e-3)
            assert result["low_confidence_ratio"] == 0.0
            assert "Low uncertainty" in result["interpretation"]

    def test_confident_prediction_low_uncertainty(self) -> None:
        prob = np.zeros((16, 16, 16), dtype=np.float32)
        prob[4:12, 4:12, 4:12] = 0.95
        result = compute_uncertainty(prob)
        assert result["low_confidence_ratio"] < 0.05
        assert "max_entropy" in result
        assert "p95_entropy" in result
        assert "boundary_uncertainty" in result


class TestAuditAggregation:
    """结构审计聚合器。"""

    def test_audit_aggregation(self, tmp_path: Path) -> None:
        pred = tmp_path / "pred.h5"
        _write_h5(pred, _make_prob_map())

        result = audit_structure(pred, resolution=(5.0, 5.0, 5.0))

        for section in ("connectivity", "topology", "uncertainty", "metadata"):
            assert section in result, f"missing section: {section}"
        assert result["connectivity"]["count"] == 2  # 8 体素块被 min_size 过滤
        assert result["connectivity"]["physical_volume_nm3"] == (64 + 27 + 8) * 125.0
        assert result["topology"]["num_components"] == 3
        assert result["uncertainty"]["low_confidence_ratio"] < 0.05
        assert result["metadata"]["resolution"] == (5.0, 5.0, 5.0)
        assert result["metadata"]["shape"] == [32, 32, 32]

    def test_missing_file_returns_error(self, tmp_path: Path) -> None:
        result = audit_structure(tmp_path / "nonexistent.h5")
        assert "error" in result
