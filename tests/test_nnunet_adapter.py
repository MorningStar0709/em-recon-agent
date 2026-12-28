"""nnUNet 适配器单元测试。"""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.state import ParsedTask
from em_recon_agent.tools.nnunet_adapter import NnUNetAdapter

@pytest.fixture
def adapter(tmp_path: Path) -> NnUNetAdapter:
    repo = tmp_path / "nnunet_data"
    repo.mkdir()
    conda = tmp_path / "conda.bat"
    conda.touch()
    return NnUNetAdapter(
        repo_path=repo,
        conda_env="myenv",
        conda_path=str(conda),
        data_root=repo,
        timeout=60,
    )


# ── run() 测试 ──────────────────────────────────────────────────────────


class TestRun:
    """测试 NnUNetAdapter.run()。"""

    def _mock_popen(self, returncode: int = 0, stdout: str = "") -> MagicMock:
        """创建模拟 Popen 对象。"""
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = list(stdout.splitlines(keepends=True)) + [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.return_value = returncode
        mock_process.kill = MagicMock()
        return mock_process

    def test_missing_mode_returns_crash(self, adapter: NnUNetAdapter) -> None:
        """缺少 mode → CRASH。"""
        result = adapter.run({})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "mode" in result.stderr.lower()

    def test_missing_dataset_id_returns_crash(self, adapter: NnUNetAdapter) -> None:
        """缺少 dataset_id → CRASH。"""
        result = adapter.run({"mode": "predict"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "dataset_id" in result.stderr.lower()

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_build_command_predict(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """predict 模式命令构造。"""
        mock_popen.return_value = self._mock_popen(returncode=0)
        adapter.run(
            {
                "mode": "predict",
                "dataset_id": "001",
                "input_folder": "/input",
                "output_folder": "/output",
            }
        )

        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "_nnunet_cli_wrapper.py" in cmd_str
        assert "predict" in cmd
        assert "-i" in cmd
        assert "/input" in cmd
        assert "-o" in cmd
        assert "/output" in cmd
        assert "-d" in cmd
        assert "001" in cmd

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_build_command_train(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """train 模式命令构造（含 config + max_num_epochs）。"""
        mock_popen.return_value = self._mock_popen(returncode=0)
        adapter.run(
            {
                "mode": "train",
                "dataset_id": "001",
                "max_num_epochs": 5,
            }
        )

        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "_nnunet_cli_wrapper.py" in cmd_str
        assert "train" in cmd
        assert "001" in cmd
        assert "3d_fullres" in cmd
        assert "--max_num_epochs" in cmd
        assert "5" in cmd

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_build_command_preprocess(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """preprocess 模式命令构造。"""
        mock_popen.return_value = self._mock_popen(returncode=0)
        adapter.run(
            {
                "mode": "preprocess",
                "dataset_id": "001",
                "verify": True,
            }
        )

        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "_nnunet_cli_wrapper.py" in cmd_str
        assert "preprocess" in cmd
        assert "--verify_dataset_integrity" in cmd

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_successful_predict(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """成功 predict → exit_code=0, output_folder 在 outputs 中。"""
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="Prediction done")
        result = adapter.run(
            {
                "mode": "predict",
                "dataset_id": "001",
                "input_folder": "/input",
                "output_folder": "/output",
            }
        )

        assert result.exit_code == 0
        assert result.ok
        assert result.error_code is None
        assert result.outputs["output_folder"] == "/output"

    def test_missing_predict_folders_returns_crash(self, adapter: NnUNetAdapter) -> None:
        """predict 模式缺少 input/output → CRASH。"""
        result = adapter.run({"mode": "predict", "dataset_id": "001"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "input_folder" in result.stderr.lower() or "output_folder" in result.stderr.lower()

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_oom_run(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """CUDA OOM → 错误分类正确。"""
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

        result = adapter.run({"mode": "train", "dataset_id": "001"})
        assert result.error_code == "OOM"
        assert result.retryable is True

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_timeout_run(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """超时 → TIMEOUT。"""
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

        result = adapter.run({"mode": "train", "dataset_id": "001"})
        assert result.exit_code == -1
        assert result.error_code == "TIMEOUT"
        assert result.retryable is True

    @patch("em_recon_agent.tools.nnunet_adapter.platform.system", return_value="Windows")
    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_nnunet_env_vars_injected(
        self, mock_popen: MagicMock, _mock_platform: MagicMock, adapter: NnUNetAdapter
    ) -> None:
        """nnUNet 环境变量应被注入子进程 env。"""
        mock_popen.return_value = self._mock_popen(returncode=0)
        adapter.run({"mode": "train", "dataset_id": "001"})

        env = mock_popen.call_args[1]["env"]
        assert "nnUNet_raw" in env
        assert "nnUNet_preprocessed" in env
        assert "nnUNet_results" in env


# ── check_env() 测试 ────────────────────────────────────────────────────


class TestCheckEnv:
    """测试 NnUNetAdapter.check_env()。"""

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.run")
    @patch.object(Path, "is_file", return_value=True)
    def test_env_vars_not_required(
        self,
        mock_is_file: MagicMock,
        mock_run: MagicMock,
        adapter: NnUNetAdapter,
    ) -> None:
        """nnUNet 环境变量不需要手动设置（_inject_nnunet_env 有默认值）→ True。"""
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"envs": ["/envs/myenv"]}', stderr=""
        )
        import os

        with patch.dict(os.environ, {}, clear=False):
            for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
                os.environ.pop(v, None)
            # check_env 不要求 nnUNet 环境变量，只检查 conda + wrapper
            assert adapter.check_env() is True

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.run")
    @patch.object(Path, "is_file", return_value=True)
    def test_all_present(
        self,
        mock_is_file: MagicMock,
        mock_run: MagicMock,
        adapter: NnUNetAdapter,
    ) -> None:
        """conda env + wrapper 存在 → True。"""
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"envs": ["/envs/myenv"]}', stderr=""
        )
        assert adapter.check_env() is True

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.run")
    def test_wrapper_missing(
        self,
        mock_run: MagicMock,
        adapter: NnUNetAdapter,
    ) -> None:
        """wrapper 脚本不存在 → False。"""
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout='{"envs": ["/envs/myenv"]}', stderr=""
        )
        # conda.bat exists (real file), but wrapper does not
        original_is_file = Path.is_file

        def fake_is_file(self: Path) -> bool:
            if "_nnunet_cli_wrapper.py" in str(self):
                return False
            return original_is_file(self)

        with patch.object(Path, "is_file", fake_is_file):
            assert adapter.check_env() is False


# ── 辅助方法测试 ────────────────────────────────────────────────────────


class TestHelpers:
    """测试辅助方法。"""

    def test_name(self, adapter: NnUNetAdapter) -> None:
        assert adapter.name == "nnunet"

    def test_required_format(self, adapter: NnUNetAdapter) -> None:
        """nnUNet adapter 应声明需要 nifti 格式。"""
        assert adapter.required_format == "nifti"

    def test_get_install_guide(self, adapter: NnUNetAdapter) -> None:
        guide = adapter.get_install_guide()
        assert "nnunetv2" in guide.lower() or "nnUNet" in guide
        assert "myenv" in guide

    def test_get_env_info(self, adapter: NnUNetAdapter) -> None:
        info = adapter.get_env_info()
        assert info["adapter"] == "nnunet"
        assert info["conda_env"] == "myenv"
        assert "nnunet_env_vars" in info

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.run")
    def test_get_missing_deps_when_nothing_set(
        self, mock_run: MagicMock, adapter: NnUNetAdapter
    ) -> None:
        import os

        mock_run.side_effect = FileNotFoundError("conda unavailable")
        with patch.dict(os.environ, {}, clear=False):
            for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
                os.environ.pop(v, None)
            missing = adapter.get_missing_deps()
            assert any("env vars" in m for m in missing)


# ── build_run_args() 测试 ─────────────────────────────────────────────────


class TestBuildRunArgs:
    """测试 NnUNetAdapter.build_run_args()。"""

    def test_build_run_args_predict(self, adapter: NnUNetAdapter) -> None:
        """reconstruction 任务应产出 predict 模式 + 必要参数"""
        state = {
            "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
            "data_path": "./data/test",
        }
        args = adapter.build_run_args(state)
        assert args["mode"] == "predict"
        assert args["dataset_id"] == "001"
        assert args["config"] == "3d_fullres"
        assert args["fold"] == "all"
        assert "input_folder" in args
        assert "output_folder" in args

    def test_build_run_args_train(self, adapter: NnUNetAdapter) -> None:
        """segmentation 任务应产出 train 模式"""
        state = {
            "parsed_task": ParsedTask(
                structure="mitochondria", task="segmentation", has_labels=True
            ),
            "data_path": "./data/test",
        }
        args = adapter.build_run_args(state)
        assert args["mode"] == "train"
        assert args["dataset_id"] == "001"
        assert args["config"] == "3d_fullres"
        assert args["fold"] == "all"
        # train 模式不应有 input_folder/output_folder
        assert "input_folder" not in args
        assert "output_folder" not in args

    def test_build_run_args_no_parsed_task(self, adapter: NnUNetAdapter) -> None:
        """无 parsed_task 应默认 predict 模式"""
        state: dict = {}
        args = adapter.build_run_args(state)
        assert args["mode"] == "predict"


# ── fine_tune() 测试 ────────────────────────────────────────────────────


class TestFineTune:
    """测试 NnUNetAdapter.fine_tune()。"""

    def _mock_popen(self, returncode: int = 0, stdout: str = "") -> MagicMock:
        mock_process = MagicMock()
        mock_process.stdout = MagicMock()
        mock_process.stdout.readline.side_effect = list(stdout.splitlines(keepends=True)) + [""]
        mock_process.stderr = MagicMock()
        mock_process.stderr.readline.side_effect = [""]
        mock_process.wait.return_value = returncode
        mock_process.kill = MagicMock()
        return mock_process

    def test_supports_fine_tune(self, adapter: NnUNetAdapter) -> None:
        """nnUNet 应支持微调。"""
        assert adapter.supports_fine_tune is True

    def test_missing_dataset_id(self, adapter: NnUNetAdapter) -> None:
        """缺少 dataset_id → CRASH。"""
        result = adapter.fine_tune({"pretrained_path": "/weights.pth"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "dataset_id" in result.stderr

    def test_missing_pretrained_path(self, adapter: NnUNetAdapter) -> None:
        """缺少 pretrained_path → CRASH。"""
        result = adapter.fine_tune({"dataset_id": "001"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "pretrained_path" in result.stderr

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_successful_fine_tune(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """成功微调 → exit_code=0, 命令包含 -pretrained_weights。"""
        mock_popen.return_value = self._mock_popen(returncode=0, stdout="Training done")
        result = adapter.fine_tune({
            "dataset_id": "001",
            "pretrained_path": "/pretrained.pth",
        })

        assert result.exit_code == 0
        assert result.ok
        assert result.error_code is None

        # 验证命令包含 -pretrained_weights
        cmd = mock_popen.call_args[0][0]
        assert "-pretrained_weights" in cmd
        idx = cmd.index("-pretrained_weights")
        assert cmd[idx + 1] == "/pretrained.pth"
        assert "train" in cmd

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_fine_tune_with_epochs(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
        """微调指定 max_num_epochs。"""
        mock_popen.return_value = self._mock_popen(returncode=0)
        adapter.fine_tune({
            "dataset_id": "001",
            "pretrained_path": "/pretrained.pth",
            "max_num_epochs": 10,
        })

        cmd = mock_popen.call_args[0][0]
        assert "--max_num_epochs" in cmd
        idx = cmd.index("--max_num_epochs")
        assert cmd[idx + 1] == "10"

    @patch("em_recon_agent.tools.nnunet_adapter.subprocess.Popen")
    def test_fine_tune_timeout(self, mock_popen: MagicMock, adapter: NnUNetAdapter) -> None:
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

        result = adapter.fine_tune({
            "dataset_id": "001",
            "pretrained_path": "/pretrained.pth",
        })
        assert result.exit_code == -1
        assert result.error_code == "TIMEOUT"
        assert result.retryable is True
