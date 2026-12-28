"""ConverterRegistry 单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from em_recon_agent.tools.converter_registry import ConverterRegistry

_CONFIG_PATH = Path(__file__).parent.parent / "configs" / "converters.yaml"


class TestConverterRegistryLoad:
    """测试 ConverterRegistry.load()。"""

    def test_load_registry(self) -> None:
        """YAML 文件可加载，包含至少 5 个转换规则。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        assert len(registry.converters) >= 5

    def test_load_nonexistent_raises(self, tmp_path: Path) -> None:
        """不存在的文件应抛出 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            ConverterRegistry.load(tmp_path / "nonexistent.yaml")


class TestConverterRegistryFind:
    """测试 ConverterRegistry.find()。"""

    def test_find_converter_exists(self) -> None:
        """hdf5 → nifti 的转换规则应存在。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        entry = registry.find("hdf5", "nifti")
        assert entry is not None
        assert entry.script == "src/em_recon_agent/scripts/convert_hdf5_to_nnunet.py"

    def test_find_converter_png_to_hdf5(self) -> None:
        """png_stack → hdf5 的转换规则应存在。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        entry = registry.find("png_stack", "hdf5")
        assert entry is not None
        assert entry.script == "src/em_recon_agent/scripts/convert_png_to_hdf5.py"

    def test_find_converter_not_exists(self) -> None:
        """不存在的转换路由应返回 None。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        entry = registry.find("png_stack", "nifti")
        assert entry is None

    def test_all_routes_present(self) -> None:
        """所有 5 条路由应存在。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        assert registry.find("png_stack", "hdf5") is not None
        assert registry.find("hdf5", "nifti") is not None
        assert registry.find("hdf5", "tiff_stack") is not None
        assert registry.find("nifti", "hdf5") is not None
        assert registry.find("tiff_stack", "hdf5") is not None


class TestConverterEntryEta:
    """测试 ConverterEntry.estimate_eta()。"""

    def test_eta_estimation(self) -> None:
        """ETA 估算应返回正数。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        entry = registry.find("hdf5", "nifti")
        assert entry is not None
        eta = entry.estimate_eta(file_size_gb=2.0)
        assert eta > 0
        # eta_seconds_per_gb=45, file_size_gb=2.0 → 90.0
        assert eta == 90.0


class TestConverterRegistryFindPath:
    """测试 ConverterRegistry.find_path()（BFS 多跳搜索）。"""

    def test_same_format(self) -> None:
        """from == to → 空路径。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("hdf5", "hdf5")
        assert path == []

    def test_single_hop(self) -> None:
        """单跳可达 → 返回 1 个 entry。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("hdf5", "nifti")
        assert path is not None
        assert len(path) == 1
        assert path[0].from_format == "hdf5"
        assert path[0].to_format == "nifti"

    def test_two_hop_png_to_nifti(self) -> None:
        """png_stack → nifti 需 2 跳（png→hdf5→nifti）。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("png_stack", "nifti")
        assert path is not None
        assert len(path) == 2
        assert path[0].from_format == "png_stack"
        assert path[0].to_format == "hdf5"
        assert path[1].from_format == "hdf5"
        assert path[1].to_format == "nifti"

    def test_two_hop_png_to_tiff(self) -> None:
        """png_stack → tiff_stack 需 2 跳（png→hdf5→tiff）。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("png_stack", "tiff_stack")
        assert path is not None
        assert len(path) == 2
        assert path[0].to_format == "hdf5"
        assert path[1].to_format == "tiff_stack"

    def test_two_hop_nifti_to_tiff(self) -> None:
        """nifti → tiff_stack 需 2 跳（nifti→hdf5→tiff）。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("nifti", "tiff_stack")
        assert path is not None
        assert len(path) == 2
        assert path[0].to_format == "hdf5"
        assert path[1].to_format == "tiff_stack"

    def test_unreachable_format(self) -> None:
        """完全不可达的格式 → None。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("png_stack", "parquet")
        assert path is None

    def test_max_hops_limits_path(self) -> None:
        """max_hops=1 时，2 跳路径不可达。"""
        registry = ConverterRegistry.load(_CONFIG_PATH)
        path = registry.find_path("png_stack", "nifti", max_hops=1)
        assert path is None

    def test_empty_registry(self) -> None:
        """空注册表 → None。"""
        registry = ConverterRegistry()
        path = registry.find_path("hdf5", "nifti")
        assert path is None
