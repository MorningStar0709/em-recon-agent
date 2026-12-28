"""线粒体形态度量模块测试：体积、暴露面表面积、分布摘要。"""

from __future__ import annotations

import numpy as np
import pytest

from em_recon_agent.scripts.mito_morphometry import (
    distribution_summary,
    instance_surface_areas,
    instance_volumes,
)


class TestInstanceVolumes:
    """逐实例体素体积。"""

    def test_two_cubes(self) -> None:
        vol = np.zeros((12, 12, 12), dtype=np.int32)
        vol[1:5, 1:5, 1:5] = 1  # 4³=64
        vol[6:9, 6:9, 6:9] = 2  # 3³=27
        ids, volumes = instance_volumes(vol)
        assert ids.tolist() == [1, 2]
        assert volumes.tolist() == [64, 27]

    def test_empty_volume(self) -> None:
        empty = np.zeros((4, 4, 4), dtype=np.int32)
        ids, volumes = instance_volumes(empty)
        assert len(ids) == 0
        assert len(volumes) == 0

    def test_single_voxel(self) -> None:
        vol = np.zeros((3, 3, 3), dtype=np.int32)
        vol[1, 1, 1] = 1
        ids, volumes = instance_volumes(vol)
        assert ids.tolist() == [1]
        assert volumes.tolist() == [1]

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32])
    def test_dtype_invariant(self, dtype: type) -> None:
        vol = np.zeros((6, 6, 6), dtype=dtype)
        vol[1:4, 1:4, 1:4] = 1
        _, volumes = instance_volumes(vol)
        assert volumes[0] == 27


class TestInstanceSurfaceAreas:
    """逐实例暴露面表面积。"""

    def test_cube_3x3x3(self) -> None:
        """3×3×3 立方体暴露面 = 6×9 = 54。"""
        vol = np.zeros((7, 7, 7), dtype=np.int32)
        vol[2:5, 2:5, 2:5] = 1
        ids, areas = instance_surface_areas(vol)
        assert ids.tolist() == [1]
        assert areas[0] == 54.0

    def test_cube_4x4x4(self) -> None:
        """4×4×4 立方体暴露面 = 6×16 = 96。"""
        vol = np.zeros((10, 10, 10), dtype=np.int32)
        vol[3:7, 3:7, 3:7] = 1
        ids, areas = instance_surface_areas(vol)
        assert areas[0] == 96.0

    def test_anisotropic_resolution(self) -> None:
        """各向异性 resolution 加权。"""
        cube = np.zeros((5, 5, 5), dtype=np.int32)
        cube[1:4, 1:4, 1:4] = 1
        # 3³ cube: z-face=9×(dy*dx), y-face=9×(dz*dx), x-face=9×(dz*dy)
        # resolution=(2,3,4) → z-face weight=3*4=12, y-face=2*4=8, x-face=2*3=6
        # total = 2*(9*12 + 9*8 + 9*6) = 2*(108+72+54) = 468
        _, areas = instance_surface_areas(cube, resolution=(2.0, 3.0, 4.0))
        assert areas[0] == 468.0

    def test_boundary_voxel_pad(self) -> None:
        """触及数组边界的单体素 → 6 面全暴露（pad 口径）。"""
        corner = np.zeros((3, 3, 3), dtype=np.uint8)
        corner[0, 0, 0] = 1
        _, areas = instance_surface_areas(corner)
        assert areas[0] == 6.0

    def test_empty_volume(self) -> None:
        empty = np.zeros((4, 4, 4), dtype=np.int32)
        ids, areas = instance_surface_areas(empty)
        assert len(ids) == 0
        assert len(areas) == 0

    def test_two_adjacent_cubes_share_face(self) -> None:
        """相邻两立方体：共享面对双方均为暴露面（非自身=暴露）。"""
        vol = np.zeros((10, 5, 5), dtype=np.int32)
        vol[1:4, 1:4, 1:4] = 1  # 3³
        vol[4:7, 1:4, 1:4] = 2  # 3³, 紧贴 id=1 的 z=4 面
        ids, areas = instance_surface_areas(vol)
        # 定义：与"非自身"相邻即暴露，包括其他实例
        # 所以共享面对 id=1 和 id=2 都算暴露面 → 各 54
        assert areas[0] == 54.0
        assert areas[1] == 54.0


class TestDistributionSummary:
    """分布统计摘要。"""

    def test_basic_stats(self) -> None:
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s = distribution_summary(values)
        assert s["count"] == 5
        assert s["min"] == 1.0
        assert s["max"] == 5.0
        assert s["median"] == 3.0
        assert s["mean"] == 3.0
        assert len(s["histogram_bins"]) == 10

    def test_empty(self) -> None:
        assert distribution_summary(np.array([])) == {}

    def test_single_value(self) -> None:
        s = distribution_summary(np.array([42.0]))
        assert s["count"] == 1
        assert s["min"] == 42.0
        assert s["max"] == 42.0
        assert s["median"] == 42.0

    def test_inf_values_filtered(self) -> None:
        """inf 值被过滤，不崩溃，且 inf_count 记录。"""
        s = distribution_summary(np.array([1.0, 2.0, np.inf, 3.0]))
        assert s["count"] == 4
        assert s["inf_count"] == 1
        assert s["max"] == 3.0  # inf 被排除
        assert s["min"] == 1.0

    def test_all_inf(self) -> None:
        """全部 inf 时返回 count + inf_count，无统计量。"""
        s = distribution_summary(np.array([np.inf, np.inf]))
        assert s["count"] == 2
        assert s["inf_count"] == 2
        assert "min" not in s
