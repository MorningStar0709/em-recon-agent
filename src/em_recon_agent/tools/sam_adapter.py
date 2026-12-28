"""SAM (micro-sam) 全自动分割适配器。

封装 micro-sam 的全自动分割模式（AMG/AIS），通过子进程调用 _sam_cli_wrapper.py。

设计:
    - micro-sam 内置 EM 专用模型 (vit_b_em_organelles)
    - 模型权重可自动下载（checkpoint_path 留空即可）
    - 3D 体积：micro-sam 原生支持 ndim=3
    - 子进程模式：通过 conda run 调用 wrapper 脚本

依赖:
    - conda 环境 `myenv`
    - micro_sam 包 (pip install micro_sam)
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

_CONFIG_PATH = str(resolve_config_file("sam.yaml"))

# SAM CLI wrapper 脚本路径
_WRAPPER = str(Path(__file__).resolve().parent.parent / "scripts" / "_sam_cli_wrapper.py")
_FINETUNE_WRAPPER = str(
    Path(__file__).resolve().parent.parent / "scripts" / "_sam_finetune_wrapper.py"
)


class SAMAdapter(ToolAdapter):
    """SAM 全自动分割适配器。"""

    def __init__(
        self,
        repo_path: str | Path,
        conda_env: str = _DEFAULT_CONDA_ENV,
        conda_path: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
    ) -> None:
        """初始化 SAM 适配器。

        Args:
            repo_path: SAM 工具路径。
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
        return "sam"

    @property
    def required_format(self) -> str:
        """micro-sam 需要 TIFF 格式数据。"""
        return "tiff_stack"

    def check_env(self) -> bool:
        """检查 micro-sam 运行环境是否就绪。

        检查项:
            1. conda 环境是否存在
            2. wrapper 脚本是否存在
            3. micro_sam 包是否可导入（可选，运行时检查）
        """
        if not self._check_conda_env():
            logger.warning("Conda env '%s' not found", self._conda_env)
            return False

        if not Path(_WRAPPER).is_file():
            logger.warning("SAM wrapper script not found: %s", _WRAPPER)
            return False

        # micro-sam 不强制要求 checkpoint_path（有模型 zoo 自动下载）
        return True

    def run(self, args: dict[str, Any]) -> ToolResult:
        """执行 micro-sam 全自动分割。

        Args:
            args: 命令参数，支持以下 key:
                - input_path (str, required): 输入 TIFF 体积路径
                - output_path (str, required): 输出 mask 路径
                - points_per_side (int, optional): 网格点密度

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
        logger.info("Running SAM: %s", " ".join(cmd))

        print(f"\n{'=' * 60}")
        print(f"  SAM automatic segmentation started (timeout={self._timeout}s)")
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
                stderr=f"{''.join(stderr_lines)}\nSAM timed out after {self._timeout}s",
                error_code="TIMEOUT",
                retryable=True,
                hints=[
                    "Reduce points_per_side (32→16)",
                    "Process fewer slices",
                    "Use MobileSAM for faster inference",
                ],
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
        """从 AgentState 构建 SAM 运行参数。"""
        cfg = self._load_config()
        data_path = state.get("data_path", "")

        return {
            "input_path": data_path,
            "output_path": str(Path(data_path) / "sam_output") if data_path else "",
            "points_per_side": cfg.get("points_per_side", 32),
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
            missing.append(f"SAM wrapper script at '{_WRAPPER}'")
        return missing

    def get_install_guide(self) -> str:
        """获取安装指引。"""
        return (
            "micro-sam installation guide:\n"
            f"  1. conda activate {self._conda_env}\n"
            "  2. pip install micro_sam\n"
            "  3. micro-sam 会自动下载 EM 模型（vit_b_em_organelles）"
        )

    def _build_command(self, cfg: dict[str, Any], args: dict[str, Any]) -> list[str]:
        """构造 micro-sam CLI 命令。"""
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
            "--model-type",
            cfg.get("model_type", "vit_b_em_organelles"),
            "--ndim",
            str(cfg.get("ndim", 3)),
            "--mode",
            cfg.get("mode", "amg"),
            "--points-per-side",
            str(args.get("points_per_side", cfg.get("points_per_side", 32))),
            "--pred-iou-thresh",
            str(cfg.get("pred_iou_thresh", 0.88)),
            "--stability-score-thresh",
            str(cfg.get("stability_score_thresh", 0.95)),
        ]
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
        """SAM 支持微调。"""
        return True

    def fine_tune(self, train_args: dict[str, Any]) -> ToolResult:
        """使用用户标注数据微调 micro-sam 模型。

        Args:
            train_args: 训练参数，支持以下 key:
                - images_dir (str, required): 训练图像目录 (TIFF/PNG)
                - labels_dir (str, required): GT 标注目录 (instance masks)
                - model_type (str, optional): SAM 模型类型
                - n_epochs (int, optional): 训练轮数
                - checkpoint_path (str, optional): 预训练权重路径
                - freeze (bool, optional): 是否冻结 encoder
                - output_path (str, optional): 输出模型路径

        Returns:
            ToolResult 错误信封，成功时 outputs 包含 checkpoint 路径。
        """
        images_dir = train_args.get("images_dir") or train_args.get("data_path", "")
        labels_dir = train_args.get("labels_dir") or train_args.get("gt_path", "")
        if not images_dir or not labels_dir:
            return ToolResult(
                exit_code=1,
                stderr="Missing required arguments: 'images_dir' and 'labels_dir'",
                error_code="CRASH",
                hints=["Provide images_dir and labels_dir for fine-tuning"],
            )

        cfg = self._load_config()
        cmd = self._build_finetune_command(cfg, train_args)
        logger.info("Running SAM fine-tune: %s", " ".join(cmd))

        print(f"\n{'=' * 60}")
        print(f"  SAM fine-tune started (timeout={self._timeout}s)")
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
                    f"SAM fine-tune timed out after {self._timeout}s"
                ),
                error_code="TIMEOUT",
                retryable=True,
                hints=["Increase timeout", "Reduce training epochs"],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        # 解析 checkpoint 路径（验证文件存在）
        output_path = train_args.get(
            "output_path",
            str(Path(images_dir).parent / "sam_finetune" / "finetuned_model.pth"),
        )
        checkpoint = ""
        if returncode == 0 and Path(output_path).is_file():
            checkpoint = output_path

        outputs: dict[str, Any] = {
            "output_path": output_path,
            "checkpoint": checkpoint,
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
        """构造 micro-sam 微调命令。"""
        cmd = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            _FINETUNE_WRAPPER,
            "--images",
            train_args.get("images_dir", ""),
            "--labels",
            train_args.get("labels_dir", ""),
            "--model-type",
            train_args.get("model_type", cfg.get("model_type", "vit_b_em_organelles")),
            "--n-epochs",
            str(train_args.get("n_epochs", cfg.get("finetune_epochs", 100))),
        ]

        checkpoint_path = train_args.get("checkpoint_path", "")
        if checkpoint_path:
            cmd.extend(["--checkpoint-path", checkpoint_path])

        output_path = train_args.get("output_path", "")
        if output_path:
            cmd.extend(["--output", output_path])

        if train_args.get("freeze", False):
            cmd.append("--freeze")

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
