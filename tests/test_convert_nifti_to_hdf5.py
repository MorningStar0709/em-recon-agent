"""NIfTI → HDF5 转换脚本单元测试。"""

from __future__ import annotations

from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pytest

from em_recon_agent.scripts.convert_nifti_to_hdf5 import convert_nifti_to_hdf5


class TestConvertNiftiToHdf5:
    """测试 NIfTI → HDF5 转换。"""

    def test_nifti_to_hdf5(self, tmp_path: Path) -> None:
        """NIfTI 文件应转为 HDF5。"""
        data = np.random.randint(0, 255, (10, 64, 64), dtype=np.uint8)
        nii_path = tmp_path / "test.nii.gz"
        nib.save(nib.Nifti1Image(data, affine=np.eye(4)), str(nii_path))

        output_dir = tmp_path / "hdf5_output"
        result = convert_nifti_to_hdf5(nii_path, output_dir / "test.h5")
        assert result.is_file()
        with h5py.File(str(result), "r") as f:
            assert "main" in f
            np.testing.assert_array_equal(f["main"][()], data)

    def test_custom_key(self, tmp_path: Path) -> None:
        """应支持自定义 HDF5 key。"""
        data = np.zeros((5, 32, 32), dtype=np.uint8)
        nii_path = tmp_path / "test.nii.gz"
        nib.save(nib.Nifti1Image(data, affine=np.eye(4)), str(nii_path))

        result = convert_nifti_to_hdf5(
            nii_path, tmp_path / "out.h5", key="volume"
        )
        with h5py.File(str(result), "r") as f:
            assert "volume" in f
            assert "main" not in f

    def test_dtype_conversion(self, tmp_path: Path) -> None:
        """非 uint8 数据应自动转为 uint8。"""
        data = np.ones((5, 16, 16), dtype=np.float32) * 100.0
        nii_path = tmp_path / "test.nii.gz"
        nib.save(nib.Nifti1Image(data, affine=np.eye(4)), str(nii_path))

        result = convert_nifti_to_hdf5(nii_path, tmp_path / "out.h5")
        with h5py.File(str(result), "r") as f:
            assert f["main"].dtype == np.uint8
            # 100.0 在 uint8 范围内，值应保留
            np.testing.assert_array_equal(f["main"][()], np.ones((5, 16, 16), dtype=np.uint8) * 100)

    def test_2d_volume_raises(self, tmp_path: Path) -> None:
        """非 3D volume 应抛出 ValueError。"""
        data = np.zeros((16, 16), dtype=np.uint8)
        nii_path = tmp_path / "test.nii.gz"
        nib.save(nib.Nifti1Image(data, affine=np.eye(4)), str(nii_path))

        with pytest.raises(ValueError, match="3D"):
            convert_nifti_to_hdf5(nii_path, tmp_path / "out.h5")

    def test_output_dir_auto_created(self, tmp_path: Path) -> None:
        """输出目录不存在时应自动创建。"""
        data = np.zeros((3, 8, 8), dtype=np.uint8)
        nii_path = tmp_path / "test.nii.gz"
        nib.save(nib.Nifti1Image(data, affine=np.eye(4)), str(nii_path))

        deep_output = tmp_path / "a" / "b" / "c" / "out.h5"
        result = convert_nifti_to_hdf5(nii_path, deep_output)
        assert result.is_file()
