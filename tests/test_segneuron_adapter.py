"""SegNeuron 适配器单元测试。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.tools.segneuron_adapter import SegNeuronAdapter


@pytest.fixture
def adapter(tmp_path: Path) -> SegNeuronAdapter:
    """创建测试用 SegNeuron 适配器。"""
    conda = tmp_path / "conda.bat"
    conda.touch()
    return SegNeuronAdapter(
        repo_path=tmp_path,
        conda_env="myenv",
        conda_path=str(conda),
    )


class TestSegNeuronAdapter:
    """测试 SegNeuronAdapter。"""

    def test_name(self, adapter: SegNeuronAdapter) -> None:
        """适配器名称应为 segneuron。"""
        assert adapter.name == "segneuron"

    def test_run_missing_input(self, adapter: SegNeuronAdapter) -> None:
        """缺少 input_path → 返回错误。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.run({"output_path": "/out"})
        assert result.exit_code == 1
        assert "input_path" in result.stderr

    def test_build_run_args(self, adapter: SegNeuronAdapter) -> None:
        """build_run_args 应从 state 提取参数。"""
        with patch.object(adapter, "_load_config", return_value={"model_path": "/model.pth"}):
            args = adapter.build_run_args({"data_path": "/data/test"})
        assert args["input_path"] == "/data/test"
        assert "segneuron_output" in args["output_path"]
        assert args["model_path"] == "/model.pth"

    def test_get_env_info(self, adapter: SegNeuronAdapter) -> None:
        """get_env_info 应返回适配器信息。"""
        info = adapter.get_env_info()
        assert info["adapter"] == "segneuron"
        assert "conda_env" in info
        assert "wrapper_path" in info

    def test_get_missing_deps_no_wrapper(self, adapter: SegNeuronAdapter) -> None:
        """wrapper 脚本缺失时 missing_deps 应包含提示。"""
        with (
            patch.object(adapter, "_check_conda_env", return_value=True),
            patch("pathlib.Path.is_file", return_value=False),
            patch.object(adapter, "_load_config", return_value={"model_path": "/model.ckpt"}),
        ):
            missing = adapter.get_missing_deps()
        assert any("wrapper" in m.lower() for m in missing)

    def test_cleanup_gpu_is_noop(self, adapter: SegNeuronAdapter) -> None:
        """cleanup_gpu 应为 no-op（子进程模式）。"""
        adapter.cleanup_gpu()

    def test_required_format(self, adapter: SegNeuronAdapter) -> None:
        """SegNeuron adapter 应声明需要 tiff_stack 格式。"""
        assert adapter.required_format == "tiff_stack"


class TestSegNeuronFineTune:
    """测试 SegNeuronAdapter.fine_tune()。"""

    def _mock_popen(self, returncode: int = 0, stdout: str = "") -> MagicMock:
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = list(stdout.splitlines(keepends=True)) + [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.return_value = returncode
        mock_process.kill = MagicMock()
        return mock_process

    def test_supports_fine_tune(self, adapter: SegNeuronAdapter) -> None:
        """SegNeuron 应支持微调。"""
        assert adapter.supports_fine_tune is True

    def test_missing_data_path(self, adapter: SegNeuronAdapter) -> None:
        """缺少 data_path → CRASH。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.fine_tune({"gt_path": "/gt"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "data_path" in result.stderr

    def test_missing_gt_path(self, adapter: SegNeuronAdapter) -> None:
        """缺少 gt_path → CRASH。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.fine_tune({"data_path": "/data"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "gt_path" in result.stderr

    @patch("em_recon_agent.tools.segneuron_adapter.subprocess.Popen")
    def test_successful_fine_tune(self, mock_popen: MagicMock, adapter: SegNeuronAdapter) -> None:
        """成功微调 → exit_code=0, checkpoint 在 outputs 中。"""
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="Done")
        with patch.object(adapter, "_load_config", return_value={"model_path": "/model.ckpt"}):
            result = adapter.fine_tune({
                "data_path": "/data/train",
                "gt_path": "/data/gt",
            })

        assert result.exit_code == 0
        assert result.ok
        assert result.error_code is None
        assert "checkpoint" in result.outputs
        assert result.outputs["checkpoint"] != ""

        # 验证命令包含微调 wrapper
        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "_segneuron_finetune_wrapper.py" in cmd_str
        assert "--data" in cmd
        assert "--gt" in cmd

    @patch("em_recon_agent.tools.segneuron_adapter.subprocess.Popen")
    def test_fine_tune_timeout(self, mock_popen: MagicMock, adapter: SegNeuronAdapter) -> None:
        """微调超时 → TIMEOUT。"""
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="test", timeout=60),
            0,
        ]
        mock_process.kill = MagicMock()
        mock_popen.return_value = mock_process

        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.fine_tune({
                "data_path": "/data/train",
                "gt_path": "/data/gt",
            })
        assert result.exit_code == -1
        assert result.error_code == "TIMEOUT"
        assert result.retryable is True
