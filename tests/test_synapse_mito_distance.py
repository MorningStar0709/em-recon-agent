"""突触-线粒体最近距离模块测试。"""

from __future__ import annotations

import numpy as np
import pytest

from em_recon_agent.scripts.synapse_mito_distance import nearest_surface_distances


class TestNearestSurfaceDistances:
    """逐突触实例到最近线粒体的表面距离。"""

    def test_known_gap_z_axis(self) -> None:
        """z 向间隔 6 体素：mito z∈[1,2], syn z∈[8,9] → 距离=6。"""
        syn = np.zeros((20, 5, 5), dtype=np.int32)
        mito = np.zeros((20, 5, 5), dtype=np.int32)
        mito[1:3, 1:3, 1:3] = 1
        syn[8:10, 1:3, 1:3] = 1
        ids, dists, zeros = nearest_surface_distances(syn, mito)
        assert ids.tolist() == [1]
        assert dists[0] == 6.0
        assert zeros == 0

    def test_resolution_scaling(self) -> None:
        """resolution=(5,1,1) 时距离 = 6×5 = 30。"""
        syn = np.zeros((20, 5, 5), dtype=np.int32)
        mito = np.zeros((20, 5, 5), dtype=np.int32)
        mito[1:3, 1:3, 1:3] = 1
        syn[8:10, 1:3, 1:3] = 1
        _, dists, _ = nearest_surface_distances(syn, mito, resolution=(5.0, 1.0, 1.0))
        assert dists[0] == 30.0

    def test_overlap_zero_distance(self) -> None:
        """突触与线粒体重叠 → 距离=0，zeros=1。"""
        syn = np.zeros((10, 5, 5), dtype=np.int32)
        mito = np.zeros((10, 5, 5), dtype=np.int32)
        mito[1:4, 1:4, 1:4] = 1
        syn[3:5, 1:4, 1:4] = 7  # z=3 与 mito 重叠
        _, dists, zeros = nearest_surface_distances(syn, mito)
        assert dists[0] == 0.0
        assert zeros == 1

    def test_empty_synapse(self) -> None:
        """无突触 → 空结果。"""
        mito = np.zeros((5, 5, 5), dtype=np.int32)
        mito[1:3, 1:3, 1:3] = 1
        empty = np.zeros((5, 5, 5), dtype=np.int32)
        ids, dists, zeros = nearest_surface_distances(empty, mito)
        assert len(ids) == 0
        assert len(dists) == 0
        assert zeros == 0

    def test_empty_mito(self) -> None:
        """无线粒体 → 距离=inf。"""
        syn = np.zeros((5, 5, 5), dtype=np.int32)
        syn[1:3, 1:3, 1:3] = 1
        empty = np.zeros((5, 5, 5), dtype=np.int32)
        ids, dists, zeros = nearest_surface_distances(syn, empty)
        assert len(ids) == 1
        assert np.isinf(dists[0])
        assert zeros == 0

    def test_multiple_synapse_instances(self) -> None:
        """多突触实例各自取最近距离。"""
        vol = np.zeros((20, 10, 10), dtype=np.int32)
        vol[5:7, 2:4, 2:4] = 1  # mito
        syn = np.zeros((20, 10, 10), dtype=np.int32)
        syn[10:12, 2:4, 2:4] = 1  # 距 mito 4 体素
        syn[15:17, 2:4, 2:4] = 2  # 距 mito 9 体素
        ids, dists, _ = nearest_surface_distances(syn, vol)
        assert ids.tolist() == [1, 2]
        assert dists[0] == 4.0
        assert dists[1] == 9.0

    @pytest.mark.parametrize("dtype", [np.uint8, np.int32])
    def test_dtype_invariant(self, dtype: type) -> None:
        """dtype 不影响结果。"""
        syn = np.zeros((10, 5, 5), dtype=dtype)
        mito = np.zeros((10, 5, 5), dtype=dtype)
        mito[1:3, 1:3, 1:3] = 1
        syn[5:7, 1:3, 1:3] = 1
        _, dists, _ = nearest_surface_distances(syn, mito)
        assert dists[0] == 3.0  # 5-2=3
