"""MitoNet 线粒体分割适配器 (empanada-dl)。

封装 empanada-dl CLI，提供环境检测和结构化执行能力。

设计:
    - 通过 _mitonet_cli_wrapper.py 子进程调用 empanada API
    - 模型权重可从 Zenodo 下载或使用预训练默认值
    - 子进程模式：通过 conda run 调用 wrapper 脚本

依赖:
    - conda 环境 `myenv`
    - empanada-dl 包 (pip install empanada-dl)
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

from em_recon_agent.defaults import get_conda_env, get_conda_path, resolve_config_file
from em_recon_agent.tools.base import ToolAdapter, ToolResult, classify_error

logger = logging.getLogger(__name__)

_DEFAULT_CONDA_ENV = get_conda_env()
_DEFAULT_TIMEOUT = 3600  # 1 hour (inference)
_FINETUNE_TIMEOUT = 7200  # 2 hours (fine-tuning)

_CONFIG_PATH = str(resolve_config_file("mitonet.yaml"))

# MitoNet CLI wrapper 脚本路径
_WRAPPER = str(Path(__file__).resolve().parent.parent / "scripts" / "_mitonet_cli_wrapper.py")
_FINETUNE_WRAPPER = str(
    Path(__file__).resolve().parent.parent / "scripts" / "_mitonet_finetune_wrapper.py"
)


class MitoNetAdapter(ToolAdapter):
    """MitoNet 线粒体分割适配器。"""

    def __init__(
        self,
        repo_path: str | Path,
        conda_env: str = _DEFAULT_CONDA_ENV,
        conda_path: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
    ) -> None:
        """初始化 MitoNet 适配器。

        Args:
            repo_path: MitoNet 工具路径。
            conda_env: conda 环境名称。
            conda_path: conda.bat 路径。
            timeout: 子进程超时秒数。
        """
        self._repo_path = Path(repo_path)
        self._conda_env = conda_env
        self._conda_path = conda_path or get_conda_path()
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "mitonet"

    @property
    def required_format(self) -> str:
        """MitoNet (empanada) 需要 TIFF 格式数据。"""
        return "tiff_stack"

    def check_env(self) -> bool:
        """检查 MitoNet 运行环境是否就绪。

        检查项:
            1. conda 环境是否存在
            2. wrapper 脚本是否存在
        """
        if not self._check_conda_env():
            logger.warning("Conda env '%s' not found", self._conda_env)
            return False

        if not Path(_WRAPPER).is_file():
            logger.warning("MitoNet wrapper script not found: %s", _WRAPPER)
            return False

        return True

    def run(self, args: dict[str, Any]) -> ToolResult:
        """执行 MitoNet CLI。

        Args:
            args: 命令参数，支持以下 key:
                - input_path (str, required): 输入 TIFF 数据路径
                - output_path (str, required): 输出路径
                - model_path (str, optional): 模型权重路径

        Returns:
            ToolResult 错误信封。
        """
        input_path = args.get("input_path", "")
        output_path = args.get("output_path", "")
        if not input_path or not output_path:
            return ToolResult(
                exit_code=1,
                stderr="Missing required arguments: 'input_path' and 'output_path'",
                error_code="CRASH",
                hints=["Provide input_path and output_path in args"],
            )

        cfg = self._load_config()
        cmd = self._build_command(cfg, args)
        logger.info("Running MitoNet: %s", " ".join(cmd))

        print(f"\n{'=' * 60}")
        print(f"  MitoNet predict started (timeout={self._timeout}s)")
        print("  Streaming output below...")
        print(f"{'=' * 60}\n")

        import os as _os

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self._repo_path),
            bufsize=1,
            env={**_os.environ, "PYTHONUNBUFFERED": "1"},
        )

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        def _read_stream(stream: Any, lines: list[str], is_err: bool = False) -> None:
            if stream is None:
                return
            for line in iter(stream.readline, ""):
                if is_err:
                    print(line, end="", file=sys.stderr)
                else:
                    print(line, end="")
                sys.stdout.flush()
                lines.append(line)
            stream.close()

        t_out = threading.Thread(
            target=_read_stream, args=(process.stdout, stdout_lines, False), daemon=True
        )
        t_err = threading.Thread(
            target=_read_stream, args=(process.stderr, stderr_lines, True), daemon=True
        )
        t_out.start()
        t_err.start()

        try:
            returncode = process.wait(timeout=self._timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-1,
                stdout="".join(stdout_lines),
                stderr=f"{''.join(stderr_lines)}\nMitoNet timed out after {self._timeout}s",
                error_code="TIMEOUT",
                retryable=True,
                hints=["Increase timeout", "Reduce input volume size"],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        outputs: dict[str, Any] = {"output_path": output_path}

        return ToolResult(
            exit_code=returncode,
            stdout=stdout,
            stderr=stderr,
            outputs=outputs,
            retryable=retryable,
            error_code=error_code,
            hints=hints,
        )

    def build_run_args(self, state: dict[str, Any]) -> dict[str, Any]:
        """从 AgentState 构建 MitoNet 运行参数。"""
        cfg = self._load_config()
        data_path = state.get("data_path", "")
        # 基础 TorchScript 模型始终从 config 取
        model_path = cfg.get("model_path", "")
        # 微调 checkpoint (state_dict) 单独传递
        checkpoint = state.get("checkpoint", "")

        # 输出目录：data_path 同级 outputs/mitonet_pred
        output_path = str(Path(data_path).parent / "outputs" / "mitonet_pred") if data_path else ""

        return {
            "input_path": data_path,
            "output_path": output_path,
            "model_path": model_path,
            "checkpoint": checkpoint,
        }

    def get_env_info(self) -> dict[str, Any]:
        """获取环境详情。"""
        return {
            "adapter": self.name,
            "repo_path": str(self._repo_path),
            "conda_env": self._conda_env,
            "config_path": _CONFIG_PATH,
            "wrapper_path": _WRAPPER,
        }

    def get_missing_deps(self) -> list[str]:
        """获取缺失的依赖。"""
        missing = []
        if not self._check_conda_env():
            missing.append(f"conda env '{self._conda_env}'")
        if not Path(_WRAPPER).is_file():
            missing.append(f"MitoNet wrapper script at '{_WRAPPER}'")
        return missing

    def get_install_guide(self) -> str:
        """获取安装指引。"""
        return (
            "MitoNet (empanada-dl) installation guide:\n"
            f"  1. conda activate {self._conda_env}\n"
            "  2. pip install empanada-dl\n"
            "  3. (optional) Download MitoNet_v1.pth from Zenodo"
        )

    @property
    def supports_fine_tune(self) -> bool:
        """MitoNet 支持微调。"""
        return True

    def fine_tune(self, train_args: dict[str, Any]) -> ToolResult:
        """使用用户标注数据微调 MitoNet。

        Args:
            train_args: 训练参数，支持以下 key:
                - data_path (str, required): 训练数据路径
                - gt_path (str, required): GT 标注路径
                - epochs (int, optional): 训练轮数
                - output_dir (str, optional): 输出目录

        Returns:
            ToolResult 错误信封，成功时 outputs 包含 checkpoint 路径。
        """
        data_path = train_args.get("data_path", "")
        gt_path = train_args.get("gt_path", "")
        if not data_path or not gt_path:
            return ToolResult(
                exit_code=1,
                stderr="Missing required arguments: 'data_path' and 'gt_path'",
                error_code="CRASH",
                hints=["Provide data_path and gt_path for fine-tuning"],
            )

        cfg = self._load_config()
        cmd = self._build_finetune_command(cfg, train_args)
        logger.info("Running MitoNet fine-tune: %s", " ".join(cmd))

        # 微调使用更长超时
        finetune_timeout = max(self._timeout, _FINETUNE_TIMEOUT)

        print(f"\n{'=' * 60}")
        print(f"  MitoNet fine-tune started (timeout={finetune_timeout}s)")
        print("  Streaming output below...")
        print(f"{'=' * 60}\n")

        import os as _os

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self._repo_path),
            bufsize=1,
            env={**_os.environ, "PYTHONUNBUFFERED": "1"},
        )

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        def _read_stream(stream: Any, lines: list[str], is_err: bool = False) -> None:
            if stream is None:
                return
            target = sys.stderr if is_err else sys.stdout
            for line in iter(stream.readline, ""):
                print(line, end="", file=target)
                target.flush()
                lines.append(line)
            stream.close()

        t_out = threading.Thread(
            target=_read_stream, args=(process.stdout, stdout_lines, False), daemon=True
        )
        t_err = threading.Thread(
            target=_read_stream, args=(process.stderr, stderr_lines, True), daemon=True
        )
        t_out.start()
        t_err.start()

        try:
            returncode = process.wait(timeout=finetune_timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-1,
                stdout="".join(stdout_lines),
                stderr=(
                    f"{''.join(stderr_lines)}\n"
                    f"MitoNet fine-tune timed out after {finetune_timeout}s"
                ),
                error_code="TIMEOUT",
                retryable=True,
                hints=["Increase timeout", "Reduce training epochs", "Use --resume to continue"],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        # 解析 checkpoint 路径（与 wrapper 保持一致：data_path.parent / "mitonet_finetune"）
        output_dir = train_args.get(
            "output_dir", str(Path(data_path).parent / "mitonet_finetune")
        )
        checkpoint = str(Path(output_dir) / "best_model.pth")

        outputs: dict[str, Any] = {
            "output_dir": output_dir,
            "checkpoint": checkpoint if returncode == 0 else "",
        }

        return ToolResult(
            exit_code=returncode,
            stdout=stdout,
            stderr=stderr,
            outputs=outputs,
            retryable=retryable,
            error_code=error_code,
            hints=hints,
        )

    def _build_finetune_command(self, cfg: dict[str, Any], train_args: dict[str, Any]) -> list[str]:
        """构造 MitoNet 微调命令。"""
        cmd = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            "-u",
            _FINETUNE_WRAPPER,
            "--data",
            train_args.get("data_path", ""),
            "--gt",
            train_args.get("gt_path", ""),
            "--epochs",
            str(train_args.get("epochs", cfg.get("finetune_epochs", 100))),
        ]

        output_dir = train_args.get("output_dir")
        if output_dir:
            cmd.extend(["--output", output_dir])

        # 解析为绝对路径（避免 cwd 依赖）
        model_path = train_args.get("model_path") or cfg.get("model_path", "")
        if model_path:
            resolved = Path(model_path)
            if not resolved.is_absolute():
                resolved = Path(self._repo_path) / resolved
            cmd.extend(["--pretrained", str(resolved)])

        # 断点续传
        resume_path = train_args.get("resume")
        if resume_path:
            cmd.extend(["--resume", resume_path])

        return cmd

    def _build_command(self, cfg: dict[str, Any], args: dict[str, Any]) -> list[str]:
        """构造 MitoNet CLI 命令。"""
        cmd = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            _WRAPPER,
            "--input",
            args.get("input_path", ""),
            "--output",
            args.get("output_path", ""),
        ]

        model_path = args.get("model_path") or cfg.get("model_path", "")
        if model_path:
            # 解析为绝对路径（避免 cwd 依赖）
            resolved = Path(model_path)
            if not resolved.is_absolute():
                resolved = Path(self._repo_path) / resolved
            cmd.extend(["--model", str(resolved)])

        # 微调 checkpoint (state_dict) 通过 --checkpoint 传递
        checkpoint = args.get("checkpoint", "")
        if checkpoint:
            cmd.extend(["--checkpoint", str(checkpoint)])

        cmd.extend(
            [
                "--seg-thr",
                str(args.get("seg_thr", cfg.get("seg_thr", 0.5))),
                "--min-size",
                str(cfg.get("min_size", 200)),
            ]
        )

        return cmd

    def _load_config(self) -> dict[str, Any]:
        """加载 YAML 配置。"""
        try:
            with open(_CONFIG_PATH) as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, yaml.YAMLError) as e:
            logger.warning("Failed to load config %s: %s", _CONFIG_PATH, e)
            return {}

    def _check_conda_env(self) -> bool:
        """检查 conda 环境是否存在。"""
        if not Path(self._conda_path).is_file():
            logger.warning("Conda not found at: %s", self._conda_path)
            return False

        import json as _json

        try:
            result = subprocess.run(
                [self._conda_path, "env", "list", "--json"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            envs = _json.loads(result.stdout).get("envs", [])
        except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
            return False

        return any(Path(p).name == self._conda_env for p in envs)
