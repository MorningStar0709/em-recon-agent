"""DataPrep Node 单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import h5py

from em_recon_agent.nodes.data_prep import data_prep_node, route_after_data_prep


class TestDataPrepNode:
    """测试 data_prep_node()。"""

    def test_data_prep_no_conversion_needed(self, tmp_path: Path) -> None:
        """数据格式已匹配时，直接通过不转换。"""
        # 创建 HDF5 文件，PyTC adapter 需要 hdf5
        h5_file = tmp_path / "data.h5"
        with h5py.File(str(h5_file), "w") as f:
            f.create_dataset("im", data=[1, 2, 3])

        state = {
            "user_query": "重建线粒体",
            "data_path": str(tmp_path),
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "messages": [],
        }
        result = data_prep_node(state)
        assert result.get("data_converted") is False
        assert result.get("data_format_detected") == "hdf5"

    def test_data_prep_dry_run_shows_plan(self, tmp_path: Path) -> None:
        """dry-run 模式下返回转换计划但不执行。"""
        # 创建 PNG 文件，PyTC adapter 需要 hdf5
        (tmp_path / "slice_001.png").write_bytes(b"fake")

        state = {
            "user_query": "重建线粒体",
            "data_path": str(tmp_path),
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "dry_run": True,
            "messages": [],
        }
        result = data_prep_node(state)
        assert result.get("data_format_detected") == "png_stack"
        assert result.get("data_converted") is False
        # dry-run 应包含转换计划信息
        plan = result.get("conversion_plan")
        assert plan is not None
        assert plan["from"] == "png_stack"
        assert plan["to"] == "hdf5"

    def test_data_prep_no_tool_group(self, tmp_path: Path) -> None:
        """无 tool_group 时返回 unknown，不转换。"""
        state = {
            "user_query": "test",
            "data_path": str(tmp_path),
            "selected_tool_group": "none",
            "messages": [],
        }
        result = data_prep_node(state)
        assert result.get("data_format_detected") == "unknown"
        assert result.get("data_converted") is False

    def test_data_prep_no_data_path(self) -> None:
        """无 data_path 时返回 unknown，不转换。"""
        state = {
            "user_query": "test",
            "data_path": "",
            "selected_tool_group": "pytc_mito",
            "messages": [],
        }
        result = data_prep_node(state)
        assert result.get("data_format_detected") == "unknown"
        assert result.get("data_converted") is False

    def test_data_prep_no_converter_found(self, tmp_path: Path) -> None:
        """无转换路径时返回 conversion_error。"""
        # 创建 PNG 文件，mock adapter 需要一个完全不可达的格式
        (tmp_path / "slice_001.png").write_bytes(b"fake")

        state = {
            "user_query": "重建线粒体",
            "data_path": str(tmp_path),
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "messages": [],
        }

        # mock adapter 需要一个 converters.yaml 中完全不可达的格式
        with patch("em_recon_agent.nodes.data_prep.get_adapter") as mock_get_adapter:
            mock_get_adapter.return_value.required_format = "parquet"
            result = data_prep_node(state)

        assert result.get("data_format_detected") == "png_stack"
        assert result.get("data_converted") is False
        assert "conversion_error" in result
        assert "No conversion path" in result["conversion_error"]

    def test_eta_based_on_actual_dir_size(self, tmp_path: Path) -> None:
        """ETA 应基于实际目录大小，而非硬编码 1.0 GB。"""
        # 创建假文件使目录大小 != 1.0 GB
        (tmp_path / "slice_001.png").write_bytes(b"\x00" * (2 * 1024 * 1024))  # 2 MB
        (tmp_path / "slice_002.png").write_bytes(b"\x00" * 1024 * 1024)  # 1 MB

        state = {
            "user_query": "test",
            "data_path": str(tmp_path),
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "dry_run": True,
            "messages": [],
        }
        result = data_prep_node(state)
        plan = result.get("conversion_plan")
        assert plan is not None
        # 3MB ≈ 0.0029 GB, eta = 30 * 0.0029 ≈ 0.087s (绝非 30s = 30 * 1.0)
        assert plan["estimated_eta_seconds"] < 1.0

    def test_subprocess_uses_uv_run_when_env_is_uv(self, tmp_path: Path) -> None:
        """当 entry.env == 'uv' 时，subprocess 命令应使用 'uv run python'。"""
        (tmp_path / "slice_001.png").write_bytes(b"fake")

        state = {
            "user_query": "test",
            "data_path": str(tmp_path),
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "dry_run": False,
            "messages": [],
        }

        with patch("em_recon_agent.nodes.data_prep.subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stderr = ""
            data_prep_node(state)
            cmd = mock_run.call_args[0][0]
            assert cmd[:3] == ["uv", "run", "python"]


class TestRouteAfterDataPrep:
    """测试 route_after_data_prep()。"""

    def test_no_error_continues(self) -> None:
        """无转换错误 → env_manager。"""
        state = {"data_format_detected": "hdf5", "data_converted": False}
        assert route_after_data_prep(state) == "env_manager"

    def test_conversion_error_stops(self) -> None:
        """有转换错误 → __end__。"""
        state = {
            "data_format_detected": "png_stack",
            "data_converted": False,
            "conversion_error": "No conversion path: png_stack → parquet",
        }
        assert route_after_data_prep(state) == "__end__"

    def test_missing_key_continues(self) -> None:
        """无 conversion_error 键 → env_manager。"""
        state = {}
        assert route_after_data_prep(state) == "env_manager"
