"""数据格式检测函数单元测试。"""

from __future__ import annotations

from pathlib import Path

import h5py

from em_recon_agent.tools.data_detector import detect_data_format


class TestDetectDataFormat:
    """测试 detect_data_format()。"""

    def test_detect_hdf5(self, tmp_path: Path) -> None:
        """HDF5 文件应被检测为 hdf5 格式。"""
        h5_file = tmp_path / "data.h5"
        with h5py.File(str(h5_file), "w") as f:
            f.create_dataset("im", data=[1, 2, 3])
        assert detect_data_format(tmp_path) == "hdf5"

    def test_detect_hdf5_alt_ext(self, tmp_path: Path) -> None:
        """.hdf5 扩展名也应被检测为 hdf5。"""
        h5_file = tmp_path / "data.hdf5"
        with h5py.File(str(h5_file), "w") as f:
            f.create_dataset("im", data=[1, 2, 3])
        assert detect_data_format(tmp_path) == "hdf5"

    def test_detect_nifti(self, tmp_path: Path) -> None:
        """NIfTI 文件应被检测为 nifti 格式。"""
        (tmp_path / "case_001_0000.nii.gz").write_bytes(b"fake")
        assert detect_data_format(tmp_path) == "nifti"

    def test_detect_tiff_stack(self, tmp_path: Path) -> None:
        """TIFF 文件目录应被检测为 tiff_stack。"""
        (tmp_path / "slice_001.tif").write_bytes(b"fake")
        (tmp_path / "slice_002.tif").write_bytes(b"fake")
        assert detect_data_format(tmp_path) == "tiff_stack"

    def test_detect_png_stack(self, tmp_path: Path) -> None:
        """PNG 文件目录应被检测为 png_stack。"""
        (tmp_path / "slice_001.png").write_bytes(b"fake")
        assert detect_data_format(tmp_path) == "png_stack"

    def test_detect_unknown(self, tmp_path: Path) -> None:
        """空目录应返回 unknown。"""
        assert detect_data_format(tmp_path) == "unknown"

    def test_detect_nonexistent_path(self) -> None:
        """不存在的路径应返回 unknown。"""
        assert detect_data_format("/nonexistent/path") == "unknown"

    def test_detect_mixed_formats_majority_wins(self, tmp_path: Path) -> None:
        """混合格式时，文件数最多的格式胜出。"""
        # 1 个 HDF5 + 3 个 PNG → png_stack
        h5_file = tmp_path / "data.h5"
        with h5py.File(str(h5_file), "w") as f:
            f.create_dataset("im", data=[1, 2, 3])
        for i in range(3):
            (tmp_path / f"slice_{i:03d}.png").write_bytes(b"fake")
        assert detect_data_format(tmp_path) == "png_stack"
