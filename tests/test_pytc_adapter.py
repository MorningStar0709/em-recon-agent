"""PyTC 适配器单元测试。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.state import ParsedTask
from em_recon_agent.tools.pytc_adapter import PyTCAdapter

_FAKE_REPO = Path("/fake/pytorch_connectomics")
_FAKE_CONDA = Path("/fake/conda.bat")


@pytest.fixture
def adapter() -> PyTCAdapter:
    return PyTCAdapter(
        repo_path=_FAKE_REPO, conda_env="myenv", conda_path=str(_FAKE_CONDA), timeout=60
    )


# ── run() 测试 ──────────────────────────────────────────────────────────


@patch("em_recon_agent.tools.pytc_adapter._check_gpu_available", return_value=(True, "GPU ok"))
class TestRun:
    """测试 PyTCAdapter.run()。"""

    def _mock_popen(self, returncode: int = 0, stdout: str = "") -> MagicMock:
        """创建模拟 Popen 对象，适配流式输出重构。"""
        mock_process = MagicMock()
        # stdout/stderr 必须是可读的流对象（有 readline 方法）
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = list(stdout.splitlines(keepends=True)) + [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.return_value = returncode
        mock_process.kill = MagicMock()
        return mock_process

    def test_missing_config_returns_crash(self, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
        result = adapter.run({})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "config" in result.stderr.lower()

    @patch("em_recon_agent.tools.pytc_adapter.platform.system", return_value="Windows")
    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_successful_run(
        self, mock_popen: MagicMock, _mock_platform: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter
    ) -> None:
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="Training complete")
        result = adapter.run({"config": "test.yaml"})

        assert result.exit_code == 0
        assert result.ok
        assert result.error_code is None
        assert result.retryable is False
        assert result.stdout == "Training complete"

        # 验证命令构造
        cmd = mock_popen.call_args[0][0]
        assert "conda.bat" in cmd[0]  # conda 完整路径
        assert "--config" in cmd
        assert "test.yaml" in cmd
        assert "--mode" in cmd
        assert "train" in cmd

        # 验证环境变量注入（抑制 FutureWarning + CUDA 内存配置）
        env = mock_popen.call_args[1]["env"]
        assert env["PYTHONWARNINGS"] == "ignore::FutureWarning"
        assert "max_split_size_mb:256" in env["PYTORCH_CUDA_ALLOC_CONF"]

    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_crash_run(self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
        mock_popen.return_value = self._mock_popen(returncode=1, stdout="RuntimeError: bad input")
        result = adapter.run({"config": "test.yaml"})

        assert result.exit_code == 1
        assert not result.ok
        assert result.error_code == "CRASH"
        assert result.retryable is False

    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_oom_run(self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [
            "CUDA out of memory. Tried to allocate 2.00 GiB\n",
            "",
        ]
        mock_process.wait.return_value = 1
        mock_process.kill = MagicMock()
        mock_popen.return_value = mock_process
        result = adapter.run({"config": "test.yaml"})

        assert result.exit_code == 1
        assert result.error_code == "OOM"
        assert result.retryable is True
        assert any("batch size" in h for h in result.hints)

    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_timeout_run(self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        # 第一次 wait 超时，第二次 wait（kill 后）正常返回
        mock_process.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="test", timeout=60),
            0,  # kill 后的 wait 返回
        ]
        mock_process.kill = MagicMock()
        mock_popen.return_value = mock_process
        result = adapter.run({"config": "test.yaml"})

        assert result.exit_code == -1
        assert result.error_code == "TIMEOUT"
        assert result.retryable is True

    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_mode_and_checkpoint_in_command(
        self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter
    ) -> None:
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="")
        adapter.run({"config": "c.yaml", "mode": "test", "checkpoint": "/ck.pt"})

        cmd = mock_popen.call_args[0][0]
        assert "--mode" in cmd
        idx_mode = cmd.index("--mode")
        assert cmd[idx_mode + 1] == "test"
        assert "--checkpoint" in cmd
        idx_ckpt = cmd.index("--checkpoint")
        assert cmd[idx_ckpt + 1] == "/ck.pt"

    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_cwd_is_repo_path(self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="")
        adapter.run({"config": "c.yaml"})

        assert mock_popen.call_args[1]["cwd"] == _FAKE_REPO

    @patch("em_recon_agent.tools.pytc_adapter.platform.system", return_value="Windows")
    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_does_not_override_existing_env(
        self, mock_popen: MagicMock, _mock_platform: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter
    ) -> None:
        """用户已设置的环境变量不应被覆盖。"""
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="")
        import os

        with patch.dict(
            os.environ,
            {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTHONWARNINGS": "default",
            },
        ):
            adapter.run({"config": "test.yaml"})

        env = mock_popen.call_args[1]["env"]
        # 用户已有值应被保留
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert env["PYTHONWARNINGS"] == "default"


# ── check_env() 测试 ────────────────────────────────────────────────────


class TestCheckEnv:
    """测试 PyTCAdapter.check_env()。"""

    def test_repo_not_found(self, adapter: PyTCAdapter) -> None:
        assert adapter.check_env() is False

    @patch("em_recon_agent.tools.pytc_adapter.subprocess.run")
    @patch.object(Path, "is_dir", return_value=True)
    @patch.object(Path, "is_file", return_value=True)
    def test_all_present(
        self,
        mock_is_file: MagicMock,
        mock_is_dir: MagicMock,
        mock_run: MagicMock,
        adapter: PyTCAdapter,
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"envs": ["/envs/myenv"]}', stderr=""
        )
        assert adapter.check_env() is True

    @patch.object(Path, "is_dir", return_value=True)
    @patch.object(Path, "is_file", return_value=False)  # conda.bat 不存在
    def test_conda_not_installed(
        self,
        mock_is_file: MagicMock,
        mock_is_dir: MagicMock,
        adapter: PyTCAdapter,
    ) -> None:
        assert adapter.check_env() is False


# ── 辅助方法测试 ────────────────────────────────────────────────────────


class TestHelpers:
    """测试辅助方法。"""

    def test_name(self, adapter: PyTCAdapter) -> None:
        assert adapter.name == "pytc"

    def test_required_format(self, adapter: PyTCAdapter) -> None:
        """PyTC adapter 应声明需要 hdf5 格式。"""
        assert adapter.required_format == "hdf5"

    def test_get_install_guide_contains_env_name(self, adapter: PyTCAdapter) -> None:
        guide = adapter.get_install_guide()
        assert "myenv" in guide
        assert "git clone" in guide

    def test_get_missing_deps_when_repo_missing(self, adapter: PyTCAdapter) -> None:
        missing = adapter.get_missing_deps()
        assert any("repo" in m.lower() for m in missing)

    def test_get_env_info(self, adapter: PyTCAdapter) -> None:
        info = adapter.get_env_info()
        assert info["adapter"] == "pytc"
        assert info["conda_env"] == "myenv"
        assert "repo_path" in info
        assert "conda_path" in info


# ── build_run_args() 测试 ────────────────────────────────────────────────


class TestBuildRunArgs:
    """测试 PyTCAdapter.build_run_args()。"""

    def test_build_run_args_test_mode(self, adapter: PyTCAdapter) -> None:
        """test 模式应产出 config + mode=test + checkpoint"""
        state = {
            "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
            "data_path": "./data/test",
            "checkpoint": "/path/to/ckpt.ckpt",
        }
        with patch.object(Path, "is_file", return_value=True):
            args = adapter.build_run_args(state)
        assert args["mode"] == "test"
        assert args["config"] == str(adapter._config_path)
        assert args["checkpoint"] == "/path/to/ckpt.ckpt"

    def test_build_run_args_train_mode(self, adapter: PyTCAdapter) -> None:
        """segmentation 任务应产出 mode=train"""
        state = {
            "parsed_task": ParsedTask(
                structure="mitochondria", task="segmentation", has_labels=True
            ),
            "data_path": "./data/test",
        }
        args = adapter.build_run_args(state)
        assert args["mode"] == "train"
        assert "checkpoint" not in args

    def test_build_run_args_oom_retry(self, adapter: PyTCAdapter) -> None:
        """OOM 重试应设置 batch_size_override"""
        from em_recon_agent.state import StepResult

        oom_step = StepResult(tool="pytc", exit_code=1, error_code="OOM", retryable=True)
        state = {
            "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
            "execution_steps": [oom_step],
        }
        args = adapter.build_run_args(state)
        assert args["batch_size_override"] == 2

    def test_build_run_args_no_parsed_task(self, adapter: PyTCAdapter) -> None:
        """无 parsed_task 应默认 test 模式"""
        state: dict = {}
        args = adapter.build_run_args(state)
        assert args["mode"] == "test"


# ── fine_tune() 测试 ────────────────────────────────────────────────────


class TestFineTune:
    """测试 PyTCAdapter.fine_tune()。"""

    def _mock_popen(self, returncode: int = 0, stdout: str = "") -> MagicMock:
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = list(stdout.splitlines(keepends=True)) + [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.return_value = returncode
        mock_process.kill = MagicMock()
        return mock_process

    def test_supports_fine_tune(self, adapter: PyTCAdapter) -> None:
        """PyTC 应支持微调。"""
        assert adapter.supports_fine_tune is True

    def test_missing_pretrained_path(self, adapter: PyTCAdapter) -> None:
        """缺少 pretrained_path → CRASH。"""
        result = adapter.fine_tune({})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "pretrained_path" in result.stderr

    @patch("em_recon_agent.tools.pytc_adapter._check_gpu_available", return_value=(True, "GPU ok"))
    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_successful_fine_tune(self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
        """成功微调 → exit_code=0, checkpoint 在 outputs 中。"""
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="Training complete")
        result = adapter.fine_tune({"pretrained_path": "/pretrained.ckpt"})

        assert result.exit_code == 0
        assert result.ok
        assert result.error_code is None

        # 验证命令包含 --checkpoint 和 --mode train
        cmd = mock_popen.call_args[0][0]
        assert "--checkpoint" in cmd
        idx = cmd.index("--checkpoint")
        assert cmd[idx + 1] == "/pretrained.ckpt"
        assert "--mode" in cmd
        idx_mode = cmd.index("--mode")
        assert cmd[idx_mode + 1] == "train"

    @patch("em_recon_agent.tools.pytc_adapter._check_gpu_available", return_value=(True, "GPU ok"))
    @patch("em_recon_agent.tools.pytc_adapter.subprocess.Popen")
    def test_fine_tune_timeout(self, mock_popen: MagicMock, _gpu: MagicMock, adapter: PyTCAdapter) -> None:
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

        result = adapter.fine_tune({"pretrained_path": "/pretrained.ckpt"})
        assert result.exit_code == -1
        assert result.error_code == "TIMEOUT"
        assert result.retryable is True
