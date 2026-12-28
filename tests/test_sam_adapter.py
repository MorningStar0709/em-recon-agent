"""SAM 适配器单元测试。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.tools.sam_adapter import SAMAdapter


@pytest.fixture
def adapter(tmp_path: Path) -> SAMAdapter:
    """创建测试用 SAM 适配器。"""
    conda = tmp_path / "conda.bat"
    conda.touch()
    return SAMAdapter(
        repo_path=tmp_path,
        conda_env="myenv",
        conda_path=str(conda),
    )


class TestSAMAdapter:
    """测试 SAMAdapter。"""

    def test_name(self, adapter: SAMAdapter) -> None:
        """适配器名称应为 sam。"""
        assert adapter.name == "sam"

    def test_run_missing_input(self, adapter: SAMAdapter) -> None:
        """缺少 input_path → 返回错误。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.run({"output_path": "/out"})
        assert result.exit_code == 1
        assert "input_path" in result.stderr

    def test_build_run_args(self, adapter: SAMAdapter) -> None:
        """build_run_args 应从 state 和 config 提取参数。"""
        cfg = {"points_per_side": 16}
        with patch.object(adapter, "_load_config", return_value=cfg):
            args = adapter.build_run_args({"data_path": "/data/test"})
        assert args["input_path"] == "/data/test"
        assert "sam_output" in args["output_path"]
        assert args["points_per_side"] == 16

    def test_get_env_info(self, adapter: SAMAdapter) -> None:
        """get_env_info 应返回适配器信息。"""
        info = adapter.get_env_info()
        assert info["adapter"] == "sam"
        assert "wrapper_path" in info

    def test_get_missing_deps_no_wrapper(self, adapter: SAMAdapter) -> None:
        """wrapper 脚本缺失时 missing_deps 应包含提示。"""
        with (
            patch.object(adapter, "_check_conda_env", return_value=True),
            patch("pathlib.Path.is_file", return_value=False),
        ):
            missing = adapter.get_missing_deps()
        assert any("wrapper" in m.lower() for m in missing)

    def test_cleanup_gpu_is_noop(self, adapter: SAMAdapter) -> None:
        """cleanup_gpu 应为 no-op（子进程模式）。"""
        adapter.cleanup_gpu()

    def test_required_format(self, adapter: SAMAdapter) -> None:
        """micro-sam adapter 应声明需要 tiff_stack 格式。"""
        assert adapter.required_format == "tiff_stack"


class TestSAMFineTune:
    """测试 SAMAdapter.fine_tune()。"""

    def _mock_popen(self, returncode: int = 0, stdout: str = "") -> MagicMock:
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = list(stdout.splitlines(keepends=True)) + [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.return_value = returncode
        mock_process.kill = MagicMock()
        return mock_process

    def test_supports_fine_tune(self, adapter: SAMAdapter) -> None:
        """SAM 应支持微调。"""
        assert adapter.supports_fine_tune is True

    def test_missing_images_dir(self, adapter: SAMAdapter) -> None:
        """缺少 images_dir → CRASH。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.fine_tune({"labels_dir": "/labels"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "images_dir" in result.stderr

    def test_missing_labels_dir(self, adapter: SAMAdapter) -> None:
        """缺少 labels_dir → CRASH。"""
        with patch.object(adapter, "_load_config", return_value={}):
            result = adapter.fine_tune({"images_dir": "/images"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "labels_dir" in result.stderr

    @patch("em_recon_agent.tools.sam_adapter.subprocess.Popen")
    def test_successful_fine_tune(self, mock_popen: MagicMock, adapter: SAMAdapter) -> None:
        """成功微调 → exit_code=0, checkpoint 在 outputs 中。"""
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="Done")
        with (
            patch.object(adapter, "_load_config", return_value={"model_type": "vit_b_em_organelles"}),
            patch("em_recon_agent.tools.sam_adapter.Path.is_file", return_value=True),
        ):
            result = adapter.fine_tune({
                "images_dir": "/data/images",
                "labels_dir": "/data/labels",
            })

        assert result.exit_code == 0
        assert result.ok
        assert result.error_code is None
        assert "checkpoint" in result.outputs
        assert result.outputs["checkpoint"] != ""

        # 验证命令包含微调 wrapper
        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "_sam_finetune_wrapper.py" in cmd_str
        assert "--images" in cmd
        assert "--labels" in cmd

    @patch("em_recon_agent.tools.sam_adapter.subprocess.Popen")
    def test_fine_tune_with_freeze(self, mock_popen: MagicMock, adapter: SAMAdapter) -> None:
        """微调带 freeze 参数。"""
        mock_popen.return_value = self._mock_popen(returncode=0)
        with patch.object(adapter, "_load_config", return_value={}):
            adapter.fine_tune({
                "images_dir": "/data/images",
                "labels_dir": "/data/labels",
                "freeze": True,
            })

        cmd = mock_popen.call_args[0][0]
        assert "--freeze" in cmd

    @patch("em_recon_agent.tools.sam_adapter.subprocess.Popen")
    def test_fine_tune_timeout(self, mock_popen: MagicMock, adapter: SAMAdapter) -> None:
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
                "images_dir": "/data/images",
                "labels_dir": "/data/labels",
            })
        assert result.exit_code == -1
        assert result.error_code == "TIMEOUT"
        assert result.retryable is True
