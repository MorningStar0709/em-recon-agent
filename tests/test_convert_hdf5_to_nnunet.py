"""HDF5 → nnUNet NIfTI 转换脚本单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pytest

from em_recon_agent.scripts.convert_hdf5_to_nnunet import (
    _generate_dataset_json,
    _load_hdf5_volume,
    _save_nifti,
    convert_generic_hdf5_to_nifti,
    convert_hdf5_to_nnunet,
)

# ── _load_hdf5_volume 测试 ──────────────────────────────────────────────


class TestLoadHdf5Volume:
    """测试 HDF5 volume 加载。"""

    def test_load_valid_h5(self, tmp_path: Path) -> None:
        """正常 HDF5 文件加载。"""
        h5_path = tmp_path / "test.h5"
        data = np.random.randint(0, 256, (10, 32, 32), dtype=np.uint8)
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("main", data=data)

        result = _load_hdf5_volume(h5_path)
        np.testing.assert_array_equal(result, data)

    def test_missing_key_raises(self, tmp_path: Path) -> None:
        """不存在的 key 抛出 KeyError。"""
        h5_path = tmp_path / "test.h5"
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("other", data=np.zeros((5, 5, 5)))

        with pytest.raises(KeyError, match="main"):
            _load_hdf5_volume(h5_path)


# ── _save_nifti 测试 ────────────────────────────────────────────────────


class TestSaveNifti:
    """测试 NIfTI 保存。"""

    def test_save_and_reload(self, tmp_path: Path) -> None:
        """保存后可正确读回。"""
        data = np.random.randint(0, 256, (10, 32, 32), dtype=np.uint8)
        out_path = tmp_path / "subdir" / "test.nii.gz"

        _save_nifti(data, out_path)

        assert out_path.exists()
        img = nib.load(str(out_path))
        loaded = np.asarray(img.dataobj)
        np.testing.assert_array_equal(loaded, data)

    def test_affine_is_identity(self, tmp_path: Path) -> None:
        """affine 矩阵为单位矩阵。"""
        data = np.zeros((5, 5, 5), dtype=np.uint8)
        out_path = tmp_path / "test.nii.gz"

        _save_nifti(data, out_path)

        img = nib.load(str(out_path))
        np.testing.assert_array_equal(img.affine, np.eye(4))


# ── _generate_dataset_json 测试 ─────────────────────────────────────────


class TestGenerateDatasetJson:
    """测试 dataset.json 生成。"""

    def test_structure(self, tmp_path: Path) -> None:
        """验证 JSON 结构完整。"""
        result = _generate_dataset_json(
            tmp_path,
            train_cases=["lucchi_train_0000"],
            test_cases=["lucchi_test_0000"],
        )

        assert result["numTraining"] == 1
        assert result["numTest"] == 1
        assert "0" in result["channel_names"]
        assert "background" in result["labels"]
        assert "mitochondria" in result["labels"]
        assert result["file_ending"] == ".nii.gz"

        # 验证 training 条目格式
        assert len(result["training"]) == 1
        assert result["training"][0]["image"].endswith("_0000.nii.gz")
        assert "imagesTr" in result["training"][0]["image"]
        assert "labelsTr" in result["training"][0]["label"]

        # 验证 test 条目格式
        assert len(result["test"]) == 1
        assert "imagesTs" in result["test"][0]["image"]

    def test_file_written(self, tmp_path: Path) -> None:
        """验证文件实际写入。"""
        _generate_dataset_json(tmp_path, [], [])
        json_path = tmp_path / "dataset.json"
        assert json_path.exists()

        with open(json_path) as f:
            loaded = json.load(f)
        assert loaded["numTraining"] == 0


# ── convert_hdf5_to_nnunet 端到端测试 ───────────────────────────────────


class TestConvertHdf5ToNnunet:
    """测试完整转换流程。"""

    def _create_test_hdf5(self, data_dir: Path) -> None:
        """创建测试用 HDF5 文件。"""
        data_dir.mkdir(parents=True, exist_ok=True)
        # 训练图像
        with h5py.File(str(data_dir / "train_im.h5"), "w") as f:
            f.create_dataset("main", data=np.random.randint(0, 256, (5, 32, 32), dtype=np.uint8))
        # 训练标签 (二值)
        with h5py.File(str(data_dir / "train_mito.h5"), "w") as f:
            label = np.zeros((5, 32, 32), dtype=np.uint8)
            label[1:3, 10:20, 10:20] = 1
            f.create_dataset("main", data=label)
        # 测试图像
        with h5py.File(str(data_dir / "test_im.h5"), "w") as f:
            f.create_dataset("main", data=np.random.randint(0, 256, (3, 32, 32), dtype=np.uint8))
        # 测试标签 (实例标签，需二值化)
        with h5py.File(str(data_dir / "test_mito.h5"), "w") as f:
            label = np.zeros((3, 32, 32), dtype=np.uint8)
            label[0:2, 5:15, 5:15] = 100
            f.create_dataset("main", data=label)

    def test_end_to_end_conversion(self, tmp_path: Path) -> None:
        """使用合成 HDF5 验证端到端转换。"""
        data_dir = tmp_path / "hdf5"
        self._create_test_hdf5(data_dir)

        output_dir = tmp_path / "Dataset001_Mito"
        result = convert_hdf5_to_nnunet(data_dir, output_dir)

        # 验证返回结构
        assert len(result["train_cases"]) == 1
        assert len(result["test_cases"]) == 1
        assert result["train_cases"][0] == "lucchi_train_0000"
        assert result["test_cases"][0] == "lucchi_test_0000"

        # 验证目录结构
        assert (output_dir / "imagesTr").is_dir()
        assert (output_dir / "labelsTr").is_dir()
        assert (output_dir / "imagesTs").is_dir()

        # 验证 NIfTI 文件存在且可加载
        train_img = output_dir / "imagesTr" / "lucchi_train_0000_0000.nii.gz"
        assert train_img.exists()
        img = nib.load(str(train_img))
        assert img.shape == (5, 32, 32)

        train_label = output_dir / "labelsTr" / "lucchi_train_0000.nii.gz"
        assert train_label.exists()

        # 验证 dataset.json
        json_path = output_dir / "dataset.json"
        assert json_path.exists()
        with open(json_path) as f:
            ds = json.load(f)
        assert ds["numTraining"] == 1
        assert ds["numTest"] == 1

    def test_label_binarization(self, tmp_path: Path) -> None:
        """实例标签应被二值化为 0/1。"""
        data_dir = tmp_path / "hdf5"
        self._create_test_hdf5(data_dir)

        output_dir = tmp_path / "Dataset001_Mito"
        convert_hdf5_to_nnunet(data_dir, output_dir)

        # 测试标签 (原值 100) 应被二值化
        test_label_path = output_dir / "labelsTs" / "lucchi_test_0000.nii.gz"
        assert test_label_path.exists()
        label_img = nib.load(str(test_label_path))
        label_data = np.asarray(label_img.dataobj)
        unique_vals = set(np.unique(label_data).tolist())
        assert unique_vals.issubset({0, 1})

    def test_missing_h5_skipped(self, tmp_path: Path) -> None:
        """缺失的 HDF5 文件应被跳过而非报错。"""
        data_dir = tmp_path / "hdf5"
        data_dir.mkdir(parents=True, exist_ok=True)
        # 只创建部分文件（无 label）
        with h5py.File(str(data_dir / "train_im.h5"), "w") as f:
            f.create_dataset("main", data=np.zeros((3, 16, 16), dtype=np.uint8))

        output_dir = tmp_path / "Dataset001_Mito"
        result = convert_hdf5_to_nnunet(data_dir, output_dir)

        # label 缺失 → train case 不应被计入
        assert len(result["train_cases"]) == 0
        assert len(result["test_cases"]) == 0

    def test_2d_volume_raises(self, tmp_path: Path) -> None:
        """非 3D volume 应抛出 ValueError。"""
        data_dir = tmp_path / "hdf5"
        data_dir.mkdir(parents=True, exist_ok=True)
        with h5py.File(str(data_dir / "train_im.h5"), "w") as f:
            f.create_dataset("main", data=np.zeros((16, 16), dtype=np.uint8))

        output_dir = tmp_path / "Dataset001_Mito"
        with pytest.raises(ValueError, match="3D"):
            convert_hdf5_to_nnunet(data_dir, output_dir)


# ── convert_generic_hdf5_to_nifti 测试 ─────────────────────────────────────


class TestConvertGenericHdf5ToNifti:
    """测试通用 HDF5 → NIfTI 转换。"""

    def test_generic_hdf5_to_nifti(self, tmp_path: Path) -> None:
        """通用 HDF5 目录应转换为 NIfTI 文件。"""
        h5_dir = tmp_path / "hdf5"
        h5_dir.mkdir()
        # 创建 2 个测试 HDF5
        for name in ("volume_a", "volume_b"):
            with h5py.File(str(h5_dir / f"{name}.h5"), "w") as f:
                f.create_dataset("main", data=np.zeros((10, 64, 64), dtype=np.uint8))

        output_dir = tmp_path / "nifti"
        results = convert_generic_hdf5_to_nifti(h5_dir, output_dir)
        assert len(results) == 2
        assert all(p.suffix == ".gz" for p in results)
        # 验证文件可加载
        for p in results:
            img = nib.load(str(p))
            assert img.shape == (10, 64, 64)

    def test_generic_no_dataset_json(self, tmp_path: Path) -> None:
        """通用模式不应生成 dataset.json。"""
        h5_dir = tmp_path / "hdf5"
        h5_dir.mkdir()
        with h5py.File(str(h5_dir / "vol.h5"), "w") as f:
            f.create_dataset("main", data=np.zeros((5, 16, 16), dtype=np.uint8))

        output_dir = tmp_path / "nifti"
        convert_generic_hdf5_to_nifti(h5_dir, output_dir)
        assert not (output_dir / "dataset.json").exists()

    def test_generic_empty_dir(self, tmp_path: Path) -> None:
        """空目录应返回空列表。"""
        h5_dir = tmp_path / "hdf5"
        h5_dir.mkdir()
        output_dir = tmp_path / "nifti"
        results = convert_generic_hdf5_to_nifti(h5_dir, output_dir)
        assert results == []
