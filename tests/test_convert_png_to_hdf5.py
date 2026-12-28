"""PNG → HDF5 转换脚本单元测试。"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from em_recon_agent.scripts.convert_png_to_hdf5 import (
    _binarize_label,
    _natural_sort_key,
    convert_generic_png_to_hdf5,
    convert_lucchi_to_hdf5,
)

# ── _natural_sort_key 测试 ──────────────────────────────────────────────


class TestNaturalSortKey:
    """测试自然排序函数。"""

    def test_numeric_ordering(self) -> None:
        """验证 1,2,10 排序而非 1,10,2。"""
        paths = [Path("10.png"), Path("2.png"), Path("1.png")]
        sorted_paths = sorted(paths, key=_natural_sort_key)
        assert [p.stem for p in sorted_paths] == ["1", "2", "10"]

    def test_zero_padded_names(self) -> None:
        """验证 mask0000, mask0001 排序。"""
        paths = [Path("mask0010.png"), Path("mask0000.png"), Path("mask0001.png")]
        sorted_paths = sorted(paths, key=_natural_sort_key)
        assert [p.stem for p in sorted_paths] == ["mask0000", "mask0001", "mask0010"]

    def test_mixed_prefix(self) -> None:
        """验证 img_1, img_2, img_10 排序。"""
        paths = [Path("img_10.png"), Path("img_1.png"), Path("img_2.png")]
        sorted_paths = sorted(paths, key=_natural_sort_key)
        assert [p.stem for p in sorted_paths] == ["img_1", "img_2", "img_10"]


# ── _binarize_label 测试 ────────────────────────────────────────────────


class TestBinarizeLabel:
    """测试标签二值化函数。"""

    def test_already_binary(self) -> None:
        """输入已是 {0, 1} → 原样返回。"""
        label = np.array([0, 1, 0, 1], dtype=np.uint8)
        result = _binarize_label(label)
        np.testing.assert_array_equal(result, label)

    def test_binary_with_255(self) -> None:
        """输入 {0, 255} → 二值化为 {0, 1}。"""
        label = np.array([0, 255, 0, 255], dtype=np.uint8)
        result = _binarize_label(label)
        expected = np.array([0, 1, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_instance_labels(self) -> None:
        """输入实例标签 {0, 5, 10, 20} → 二值化为 {0, 1}。"""
        label = np.array([0, 5, 10, 20, 0], dtype=np.uint8)
        result = _binarize_label(label)
        expected = np.array([0, 1, 1, 1, 0], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_all_zeros(self) -> None:
        """输入全 0 → 输出全 0。"""
        label = np.zeros((10, 10), dtype=np.uint8)
        result = _binarize_label(label)
        np.testing.assert_array_equal(result, label)


# ── convert_lucchi_to_hdf5 端到端测试 ───────────────────────────────────


class TestConvertLucchiToHdf5:
    """测试完整转换流程。"""

    def test_end_to_end_conversion(self, tmp_path: Path) -> None:
        """使用合成 PNG 验证端到端转换流程。"""
        # 准备测试数据
        data_root = tmp_path / "lucchi"
        for split in ("Train_In", "Train_Out", "Test_In", "Test_Out"):
            (data_root / split).mkdir(parents=True)

        # 创建合成 PNG (3x64x64)
        for i in range(3):
            # 输入图像: 灰度
            img_data = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
            Image.fromarray(img_data, mode="L").save(data_root / "Train_In" / f"{i + 1}.png")
            Image.fromarray(img_data, mode="L").save(data_root / "Test_In" / f"mask{i:04d}.png")

            # 标签: 实例标签 (0, 100, 200)
            label_data = np.zeros((64, 64), dtype=np.uint8)
            label_data[10:30, 10:30] = 100
            label_data[40:60, 40:60] = 200
            Image.fromarray(label_data, mode="L").save(data_root / "Train_Out" / f"{i + 1}.png")
            Image.fromarray(label_data, mode="L").save(data_root / "Test_Out" / f"mask{i:04d}.png")

        # 执行转换
        output_dir = tmp_path / "output"
        results = convert_lucchi_to_hdf5(data_root, output_dir)

        # 验证输出文件
        assert len(results) == 4
        for name in ("train_im", "train_label", "test_im", "test_label"):
            assert name in results
            assert results[name].exists()

        # 验证 HDF5 内容
        for h5_name in ("train_im.h5", "test_im.h5"):
            h5_path = output_dir / h5_name
            with h5py.File(h5_path, "r") as f:
                assert "main" in f
                data = f["main"]
                assert data.shape == (3, 64, 64)
                assert data.dtype == np.uint8

        for h5_name in ("train_mito.h5", "test_mito.h5"):
            h5_path = output_dir / h5_name
            with h5py.File(h5_path, "r") as f:
                data = f["main"][()]
                assert data.shape == (3, 64, 64)
                assert data.dtype == np.uint8
                # 标签应已二值化
                unique_vals = set(np.unique(data).tolist())
                assert unique_vals.issubset({0, 1})

    def test_missing_directory_raises(self, tmp_path: Path) -> None:
        """数据根目录不存在时抛出异常。"""
        data_root = tmp_path / "nonexistent"
        output_dir = tmp_path / "output"

        with pytest.raises(FileNotFoundError):
            convert_lucchi_to_hdf5(data_root, output_dir)


# ── convert_generic_png_to_hdf5 测试 ──────────────────────────────────────


class TestConvertGenericPngToHdf5:
    """测试通用 PNG → HDF5 转换。"""

    def test_generic_png_to_hdf5(self, tmp_path: Path) -> None:
        """通用 PNG 目录应转换为单个 HDF5 文件。"""
        png_dir = tmp_path / "pngs"
        png_dir.mkdir()
        # 创建 3 张测试 PNG
        for i in range(3):
            img = Image.new("L", (64, 64), color=i * 80)
            img.save(png_dir / f"slice_{i:03d}.png")

        output_dir = tmp_path / "output"
        output_dir.mkdir()
        result = convert_generic_png_to_hdf5(png_dir, output_dir / "test.h5")
        assert result.is_file()
        with h5py.File(str(result), "r") as f:
            assert "main" in f
            assert f["main"].shape == (3, 64, 64)

    def test_generic_rgb_png_to_hdf5(self, tmp_path: Path) -> None:
        """RGB PNG 应自动转灰度后写入 HDF5。"""
        png_dir = tmp_path / "pngs"
        png_dir.mkdir()
        for i in range(2):
            img = Image.new("RGB", (32, 32), color=(i * 100, 0, 0))
            img.save(png_dir / f"img_{i}.png")

        output_dir = tmp_path / "output"
        output_dir.mkdir()
        result = convert_generic_png_to_hdf5(png_dir, output_dir / "vol.h5")
        assert result.is_file()
        with h5py.File(str(result), "r") as f:
            assert f["main"].shape == (2, 32, 32)
            assert f["main"].dtype == np.uint8

    def test_generic_custom_key(self, tmp_path: Path) -> None:
        """应支持自定义 HDF5 key。"""
        png_dir = tmp_path / "pngs"
        png_dir.mkdir()
        img = Image.new("L", (8, 8), color=128)
        img.save(png_dir / "single.png")

        output_dir = tmp_path / "output"
        output_dir.mkdir()
        result = convert_generic_png_to_hdf5(
            png_dir, output_dir / "vol.h5", key="volume"
        )
        with h5py.File(str(result), "r") as f:
            assert "volume" in f
            assert "main" not in f
