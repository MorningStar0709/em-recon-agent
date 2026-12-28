"""MitoNet 适配器单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from em_recon_agent.tools.mitonet_adapter import MitoNetAdapter


@pytest.fixture
def adapter(tmp_path: Path) -> MitoNetAdapter:
    """创建测试用 MitoNet 适配器。"""
    conda = tmp_path / "conda.bat"
    conda.touch()
    return MitoNetAdapter(
        repo_path=tmp_path,
        conda_env="myenv",
        conda_path=str(conda),
    )


class TestMitoNetAdapter:
    """测试 MitoNetAdapter。"""

    def test_name(self, adapter: MitoNetAdapter) -> None:
        """适配器名称应为 mitonet。"""
        assert adapter.name == "mitonet"

    def test_run_missing_input(self, adapter: MitoNetAdapter) -> None:
        """缺少 input_path → 返回错误。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.run({"output_path": "/out"})
        assert result.exit_code == 1
        assert "input_path" in result.stderr

    def test_build_run_args(self, adapter: MitoNetAdapter) -> None:
        """build_run_args 应从 state 提取参数。"""
        with patch.object(adapter, "_load_config", return_value={"model_path": "/mito.pth"}):
            args = adapter.build_run_args({"data_path": "/data/test"})
        assert args["input_path"] == "/data/test"
        assert "mitonet_pred" in args["output_path"]
        assert args["model_path"] == "/mito.pth"

    def test_get_env_info(self, adapter: MitoNetAdapter) -> None:
        """get_env_info 应返回适配器信息。"""
        info = adapter.get_env_info()
        assert info["adapter"] == "mitonet"
        assert "conda_env" in info
        assert "wrapper_path" in info

    def test_get_missing_deps_no_wrapper(self, adapter: MitoNetAdapter) -> None:
        """wrapper 脚本缺失时 missing_deps 应包含提示。"""
        with (
            patch.object(adapter, "_check_conda_env", return_value=True),
            patch("pathlib.Path.is_file", return_value=False),
        ):
            missing = adapter.get_missing_deps()
        assert any("wrapper" in m.lower() for m in missing)

    def test_cleanup_gpu_is_noop(self, adapter: MitoNetAdapter) -> None:
        """cleanup_gpu 应为 no-op（子进程模式）。"""
        adapter.cleanup_gpu()

    def test_required_format(self, adapter: MitoNetAdapter) -> None:
        """MitoNet adapter 应声明需要 tiff_stack 格式。"""
        assert adapter.required_format == "tiff_stack"
