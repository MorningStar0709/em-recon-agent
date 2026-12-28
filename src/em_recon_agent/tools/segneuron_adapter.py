"""SegNeuron 神经元分割适配器。

封装 SegNeuron CLI，提供环境检测和结构化执行能力。

设计:
    - 通过 _segneuron_cli_wrapper.py 子进程调用 SegNeuron 推理
    - SegNeuron 推理分两步：Affinity 推理 + FRMC 后处理
    - 需要 SegNeuron 源码目录和模型权重
    - 子进程模式：通过 conda run 调用 wrapper 脚本

依赖:
    - conda 环境（SegNeuron 预打包环境或 myenv）
    - SegNeuron 源码 + SegNeuronModel.ckpt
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
_DEFAULT_TIMEOUT = 3600  # 1 hour

_CONFIG_PATH = str(resolve_config_file("segneuron.yaml"))

# SegNeuron CLI wrapper 脚本路径
_WRAPPER = str(Path(__file__).resolve().parent.parent / "scripts" / "_segneuron_cli_wrapper.py")
_FINETUNE_WRAPPER = str(
    Path(__file__).resolve().parent.parent / "scripts" / "_segneuron_finetune_wrapper.py"
)


class SegNeuronAdapter(ToolAdapter):
    """SegNeuron 神经元分割适配器。"""

    def __init__(
        self,
        repo_path: str | Path,
        conda_env: str = _DEFAULT_CONDA_ENV,
        conda_path: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
    ) -> None:
        """初始化 SegNeuron 适配器。

        Args:
            repo_path: SegNeuron 工具路径。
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
        return "segneuron"

    @property
    def required_format(self) -> str:
        """SegNeuron 需要 TIFF 格式数据（imageio.volread）。"""
        return "tiff_stack"

    def check_env(self) -> bool:
        """检查 SegNeuron 运行环境是否就绪。

        检查项:
            1. conda 环境是否存在
            2. wrapper 脚本是否存在
            3. 配置文件中 model_path 是否已填写
        """
        if not self._check_conda_env():
            logger.warning("Conda env '%s' not found", self._conda_env)
            return False

        if not Path(_WRAPPER).is_file():
            logger.warning("SegNeuron wrapper script not found: %s", _WRAPPER)
            return False

        cfg = self._load_config()
        if not cfg.get("model_path"):
            logger.warning("SegNeuron model_path not configured in segneuron.yaml")
            return False

        return True

    def run(self, args: dict[str, Any]) -> ToolResult:
        """执行 SegNeuron CLI。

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
        logger.info("Running SegNeuron: %s", " ".join(cmd))

        print(f"\n{'=' * 60}")
        print(f"  SegNeuron predict started (timeout={self._timeout}s)")
        print("  Streaming output below...")
        print(f"{'=' * 60}\n")

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self._repo_path),
            bufsize=1,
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
                stderr=f"{''.join(stderr_lines)}\nSegNeuron timed out after {self._timeout}s",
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
        """从 AgentState 构建 SegNeuron 运行参数。

        SegNeuron wrapper 期望单个 TIFF 文件路径，而非目录。
        当 data_path 是目录时，自动查找其中的第一个 TIFF 文件。
        """
        cfg = self._load_config()
        # 优先使用转换后的数据路径（DataPrep 节点设置）
        data_path = state.get("converted_data_path") or state.get("data_path", "")

        input_path = data_path
        if data_path and Path(data_path).is_dir():
            tiff_files = sorted(Path(data_path).glob("*.tif"))
            if tiff_files:
                input_path = str(tiff_files[0])
                logger.info(
                    "data_path is a directory, using first TIFF file: %s",
                    input_path,
                )

        return {
            "input_path": input_path,
            "output_path": str(Path(data_path) / "segneuron_output") if data_path else "",
            "model_path": cfg.get("model_path", ""),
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
            missing.append(f"SegNeuron wrapper script at '{_WRAPPER}'")
        cfg = self._load_config()
        if not cfg.get("model_path"):
            missing.append("SegNeuron model weights (model_path not configured)")
        return missing

    def get_install_guide(self) -> str:
        """获取安装指引。"""
        return (
            "SegNeuron installation guide:\n"
            "  1. pip install attrdict3 (in conda myenv)\n"
            "  2. git clone https://github.com/yanchaoz/SegNeuron.git third_party/segneuron/\n"
            "  3. Download SegNeuronModel.ckpt from HuggingFace (yanchaoz/SegNeuron)\n"
            "  4. Update configs/segneuron.yaml with model_path"
        )

    def _build_command(self, cfg: dict[str, Any], args: dict[str, Any]) -> list[str]:
        """构造 SegNeuron CLI 命令。"""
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
            cmd.extend(["--model", model_path])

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

    @property
    def supports_fine_tune(self) -> bool:
        """SegNeuron 支持微调。"""
        return True

    def fine_tune(self, train_args: dict[str, Any]) -> ToolResult:
        """使用用户标注数据微调 SegNeuron 模型。

        Args:
            train_args: 训练参数，支持以下 key:
                - data_path (str, required): 训练数据路径 (TIFF)
                - gt_path (str, required): GT 标注路径 (instance masks)
                - pretrained_path (str, optional): 预训练权重路径
                - iters (int, optional): 训练迭代数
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
        logger.info("Running SegNeuron fine-tune: %s", " ".join(cmd))

        print(f"\n{'=' * 60}")
        print(f"  SegNeuron fine-tune started (timeout={self._timeout}s)")
        print("  Streaming output below...")
        print(f"{'=' * 60}\n")

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(self._repo_path),
            bufsize=1,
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
            returncode = process.wait(timeout=self._timeout)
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
                    f"SegNeuron fine-tune timed out after {self._timeout}s"
                ),
                error_code="TIMEOUT",
                retryable=True,
                hints=["Increase timeout", "Reduce training iterations"],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        # 解析 checkpoint 路径
        output_dir = train_args.get(
            "output_dir", str(Path(data_path).parent / "segneuron_finetune")
        )
        checkpoint = str(Path(output_dir) / "finetune_model.pth")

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
        """构造 SegNeuron 微调命令。"""
        cmd = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            _FINETUNE_WRAPPER,
            "--data",
            train_args.get("data_path", ""),
            "--gt",
            train_args.get("gt_path", ""),
            "--iters",
            str(train_args.get("iters", cfg.get("finetune_iters", 10000))),
        ]

        pretrained = train_args.get("pretrained_path") or cfg.get("model_path", "")
        if pretrained:
            cmd.extend(["--pretrained", pretrained])

        output_dir = train_args.get("output_dir")
        if output_dir:
            cmd.extend(["--output", output_dir])

        cmd.extend(["--segneuron-root", str(self._repo_path)])

        return cmd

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
