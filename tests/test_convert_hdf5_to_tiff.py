"""HDF5 → TIFF 转换脚本单元测试。"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import tifffile

from em_recon_agent.scripts.convert_hdf5_to_tiff import convert_hdf5_to_tiff


class TestConvertHdf5ToTiff:
    """测试 HDF5 → TIFF 转换。"""

    def test_hdf5_to_tiff(self, tmp_path: Path) -> None:
        """HDF5 volume 应转为 TIFF stack。"""
        h5_path = tmp_path / "test.h5"
        data = np.random.randint(0, 255, (10, 64, 64), dtype=np.uint8)
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("main", data=data)

        output_dir = tmp_path / "tiff_output"
        result = convert_hdf5_to_tiff(h5_path, output_dir / "volume.tif")
        assert result.is_file()
        tiff_data = tifffile.imread(str(result))
        assert tiff_data.shape == (10, 64, 64)
        np.testing.assert_array_equal(tiff_data, data)

    def test_custom_key(self, tmp_path: Path) -> None:
        """应支持自定义 HDF5 key。"""
        h5_path = tmp_path / "test.h5"
        data = np.zeros((5, 32, 32), dtype=np.uint8)
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("volume", data=data)

        result = convert_hdf5_to_tiff(h5_path, tmp_path / "out.tif", key="volume")
        assert result.is_file()
        loaded = tifffile.imread(str(result))
        np.testing.assert_array_equal(loaded, data)

    def test_missing_key_auto_detect(self, tmp_path: Path) -> None:
        """指定 key 不存在时，应自动探测其他 3D dataset。"""
        h5_path = tmp_path / "test.h5"
        data = np.zeros((5, 16, 16), dtype=np.uint8)
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("other", data=data)

        result = convert_hdf5_to_tiff(h5_path, tmp_path / "out.tif")
        assert result.is_file()
        loaded = tifffile.imread(str(result))
        np.testing.assert_array_equal(loaded, data)

    def test_no_3d_dataset_raises(self, tmp_path: Path) -> None:
        """无任何 3D dataset 时应抛出 KeyError。"""
        h5_path = tmp_path / "test.h5"
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("1d_data", data=np.zeros(10, dtype=np.uint8))

        with pytest.raises(KeyError, match="No 3D dataset"):
            convert_hdf5_to_tiff(h5_path, tmp_path / "out.tif")

    def test_2d_volume_raises(self, tmp_path: Path) -> None:
        """非 3D volume 应抛出 ValueError。"""
        h5_path = tmp_path / "test.h5"
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("main", data=np.zeros((16, 16), dtype=np.uint8))

        with pytest.raises(ValueError, match="3D"):
            convert_hdf5_to_tiff(h5_path, tmp_path / "out.tif")

    def test_output_dir_auto_created(self, tmp_path: Path) -> None:
        """输出目录不存在时应自动创建。"""
        h5_path = tmp_path / "test.h5"
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("main", data=np.zeros((3, 8, 8), dtype=np.uint8))

        deep_output = tmp_path / "a" / "b" / "c" / "out.tif"
        result = convert_hdf5_to_tiff(h5_path, deep_output)
        assert result.is_file()

    def test_dtype_conversion(self, tmp_path: Path) -> None:
        """非 uint8 数据应自动转为 uint8。"""
        h5_path = tmp_path / "test.h5"
        data = np.ones((5, 16, 16), dtype=np.float32) * 100.0
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("main", data=data)

        result = convert_hdf5_to_tiff(h5_path, tmp_path / "out.tif")
        loaded = tifffile.imread(str(result))
        assert loaded.dtype == np.uint8
        # 100.0 在 uint8 范围内，值应保留
        np.testing.assert_array_equal(loaded, np.ones((5, 16, 16), dtype=np.uint8) * 100)

    def test_hdf_extension(self, tmp_path: Path) -> None:
        """.hdf 扩展名文件应被正常处理。"""
        hdf_path = tmp_path / "test.hdf"
        data = np.random.randint(0, 255, (5, 32, 32), dtype=np.uint8)
        with h5py.File(str(hdf_path), "w") as f:
            f.create_dataset("main", data=data)

        result = convert_hdf5_to_tiff(hdf_path, tmp_path / "out.tif")
        assert result.is_file()
        loaded = tifffile.imread(str(result))
        np.testing.assert_array_equal(loaded, data)

    def test_nested_key(self, tmp_path: Path) -> None:
        """嵌套 key 路径（如 volumes/raw）应被正确处理。"""
        h5_path = tmp_path / "test.h5"
        data = np.random.randint(0, 255, (5, 32, 32), dtype=np.uint8)
        with h5py.File(str(h5_path), "w") as f:
            grp = f.create_group("volumes")
            grp.create_dataset("raw", data=data)

        result = convert_hdf5_to_tiff(h5_path, tmp_path / "out.tif", key="volumes/raw")
        assert result.is_file()
        loaded = tifffile.imread(str(result))
        np.testing.assert_array_equal(loaded, data)
