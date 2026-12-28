"""PyTC (PyTorch Connectomics) CLI 适配器。

封装 PyTC 的 `scripts/main.py` CLI，提供环境检测和结构化执行能力。

CLI 格式:
    python scripts/main.py --config <yaml> [--mode train|test] [--checkpoint <path>]

依赖:
    - conda 环境 `pytc` (或自定义名称)
    - pytorch_connectomics 仓库本地路径
"""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

from em_recon_agent.defaults import PROJECT_ROOT, get_conda_env, get_conda_path, resolve_config_file
from em_recon_agent.tools.base import ToolAdapter, ToolResult, classify_error

logger = logging.getLogger(__name__)

_DEFAULT_CONDA_ENV = get_conda_env()
_DEFAULT_TIMEOUT = 7200  # 2 hours
_DEFAULT_CONFIG_PATH = resolve_config_file("lucchi_pp.yaml")

# PyTC mode mapping by task type
_MODE_BY_TASK: dict[str, str] = {
    "segmentation": "train",
    "reconstruction": "test",
    "quantification": "test",
}


def _check_gpu_available(min_free_mb: int = 4000) -> tuple[bool, str]:
    """GPU 前置检查：确认 CUDA 可用且有足够显存。"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return False, "nvidia-smi failed (GPU driver issue?)"
        free_mb = int(result.stdout.strip().split("\n")[0].strip())
        if free_mb < min_free_mb:
            return False, f"Insufficient GPU memory: {free_mb} MB free, need >= {min_free_mb} MB"
        return True, f"GPU available ({free_mb} MB free)"
    except FileNotFoundError:
        return False, "nvidia-smi not found (no NVIDIA driver?)"
    except (subprocess.TimeoutExpired, ValueError) as e:
        return False, f"GPU check failed: {e}"


def _scan_output_files(config_path: str) -> list[str]:
    """从 YAML 配置的 save_path 中扫描推理产物 HDF5 文件。

    读取配置中的 `save_path` 字段，在其下递归查找最近生成的 .h5 文件。
    返回空列表表示未找到产物（非错误，可能处于训练等无产物阶段）。
    """
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        save_path = cfg.get("save_path", "")
        if not save_path:
            return []
        # 相对路径解析为项目根目录下的绝对路径
        output_dir = Path(save_path)
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir
        if not output_dir.is_dir():
            return []
        # 查找最近 10 分钟内生成的 .h5 文件（排除训练数据文件）
        import time

        now = time.time()
        cutoff = now - 600  # 10 minutes
        result = []
        for ckpt_file in sorted(output_dir.rglob("*.h5")):
            try:
                if ckpt_file.stat().st_mtime >= cutoff:
                    result.append(str(ckpt_file))
            except OSError:
                continue
        return result
    except Exception as e:
        logger.warning("Failed to scan output files: %s", e)
        return []


def _check_output_cache(config_path: str, args: dict[str, Any]) -> dict[str, Any] | None:
    """检查输出缓存：如果产物已存在则跳过推理。

    规则：
      - 仅 test 模式启用缓存
      - 输出目录中已有 .h5 文件且不比 checkpoint 旧 → 命中
      - 返回 cached 结果 dict，或 None（未命中）
    """
    if args.get("mode") != "test":
        return None

    # 扫描所有输出 .h5 文件（不限时间）
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        save_path = cfg.get("save_path", "")
        if not save_path:
            return None
        output_dir = Path(save_path)
        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir
        if not output_dir.is_dir():
            return None
        existing = sorted(str(p) for p in output_dir.rglob("*.h5"))
    except Exception:
        return None

    if not existing:
        return None

    checkpoint = args.get("checkpoint")
    if checkpoint:
        try:
            ckpt_mtime = Path(checkpoint).stat().st_mtime
            all_fresh = all(Path(f).stat().st_mtime >= ckpt_mtime - 60 for f in existing)
            if not all_fresh:
                return None
        except OSError:
            return None

    return {
        "mode": args.get("mode", "test"),
        "stdout": "[cached] Output files already exist, skipping execution",
        "outputs": {
            "config": str(config_path),
            "output_files": existing,
            "cached": True,
        },
    }


class PyTCAdapter(ToolAdapter):
    """PyTorch Connectomics CLI 适配器。"""

    def __init__(
        self,
        repo_path: str | Path,
        conda_env: str = _DEFAULT_CONDA_ENV,
        conda_path: str | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
        config_path: str | Path | None = None,
    ) -> None:
        self._repo_path = Path(repo_path)
        self._conda_env = conda_env
        self._conda_path = conda_path or get_conda_path()
        self._timeout = timeout
        self._config_path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH

    @property
    def name(self) -> str:
        return "pytc"

    @property
    def required_format(self) -> str:
        """PyTC 需要 HDF5 格式数据。"""
        return "hdf5"

    def check_env(self) -> bool:
        """检查 PyTC 运行环境是否就绪。

        检查项:
            1. conda 环境是否存在
            2. pytorch_connectomics 仓库目录是否存在
            3. scripts/main.py 入口是否存在
        """
        if not self._repo_path.is_dir():
            logger.warning("PyTC repo not found: %s", self._repo_path)
            return False

        main_script = self._repo_path / "scripts" / "main.py"
        if not main_script.is_file():
            logger.warning("PyTC main.py not found: %s", main_script)
            return False

        if not self._check_conda_env():
            logger.warning("Conda env '%s' not found", self._conda_env)
            return False

        return True

    def run(self, args: dict[str, Any]) -> ToolResult:
        """执行 PyTC CLI。

        Args:
            args: 命令参数，支持以下 key:
                - config (str, required): YAML 配置文件路径
                - mode (str, optional): 运行模式 "train"|"test"，默认 "train"
                - checkpoint (str, optional): checkpoint 路径 (test 模式必需)

        Returns:
            ToolResult 错误信封。
        """
        config = args.get("config")
        if not config:
            return ToolResult(
                exit_code=1,
                stderr="Missing required argument: 'config'",
                error_code="CRASH",
                hints=["Provide config path in args: {'config': '<yaml_path>'}"],
            )

        # 检查输出缓存：如果产物已存在且不比 checkpoint 旧，跳过执行
        cached = _check_output_cache(config, args)
        if cached is not None:
            logger.info("Cache HIT for %s (mode=%s), skipping execution", config, cached["mode"])
            return ToolResult(
                exit_code=0,
                stdout=cached["stdout"],
                outputs=cached["outputs"],
                retryable=False,
                error_code=None,
                hints=[],
            )

        cmd = self._build_command(config, args)
        logger.info("Running PyTC: %s (cwd=%s)", " ".join(cmd), self._repo_path)

        # Build subprocess env: inherit parent, then conditionally inject
        env = {**os.environ}
        # 注入 PROJECT_ROOT 供 omegaconf 配置解析
        from em_recon_agent.defaults import PROJECT_ROOT

        env.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
        # Only suppress FutureWarning if user hasn't configured warnings
        if "PYTHONWARNINGS" not in env:
            env["PYTHONWARNINGS"] = "ignore::FutureWarning"
        # Windows-only CUDA memory config (expandable_segments unsupported on Windows)
        if "PYTORCH_CUDA_ALLOC_CONF" not in env and platform.system() == "Windows":
            env["PYTORCH_CUDA_ALLOC_CONF"] = (
                "max_split_size_mb:256,garbage_collection_threshold:0.8"
            )

        # GPU 前置检查（训练/推理均需要）
        gpu_ok, gpu_msg = _check_gpu_available()
        if not gpu_ok:
            logger.error("GPU pre-check failed: %s", gpu_msg)
            return ToolResult(
                exit_code=1,
                stderr=f"GPU pre-check failed: {gpu_msg}",
                error_code="CRASH",
                retryable=True,
                hints=["Wait for other GPU tasks to finish", "Check nvidia-smi"],
            )
        logger.info("GPU check: %s", gpu_msg)

        # 流式输出：启动子进程，双线程分别读取 stdout/stderr 避免死锁
        logger.info("PyTC %s started (timeout=%ds)", args.get('mode', 'run'), self._timeout)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self._repo_path,
            env=env,
            bufsize=1,
        )

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []

        def _read_stream(stream: Any, lines: list[str], is_err: bool = False) -> None:
            """从流中读取行，输出到终端并收集到列表。"""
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
        except KeyboardInterrupt:
            logger.warning("Interrupted by user, terminating PyTC process...")
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-2,
                stdout="".join(stdout_lines),
                stderr=f"{''.join(stderr_lines)}\nInterrupted by user (Ctrl+C)",
                error_code="CRASH",
                retryable=True,
                hints=["Re-run the command to resume from checkpoint"],
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-1,
                stdout="".join(stdout_lines),
                stderr=f"{''.join(stderr_lines)}\nPyTC timed out after {self._timeout}s",
                error_code="TIMEOUT",
                retryable=True,
                hints=[
                    "Increase timeout parameter",
                    "Reduce input volume size",
                    "Use smaller patch size in config",
                ],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        outputs: dict[str, Any] = {"config": str(config)}

        # 成功后扫描输出目录，收集产物文件路径
        if returncode == 0:
            output_files = _scan_output_files(config)
            if output_files:
                outputs["output_files"] = output_files
                logger.info("Detected %d output file(s): %s", len(output_files), output_files)

        return ToolResult(
            exit_code=returncode,
            stdout=stdout,
            stderr=stderr,
            outputs=outputs,
            retryable=retryable,
            error_code=error_code,
            hints=hints,
        )

    def get_env_info(self) -> dict[str, Any]:
        """获取环境详情。"""
        return {
            "adapter": self.name,
            "repo_path": str(self._repo_path),
            "conda_env": self._conda_env,
            "conda_path": self._conda_path,
            "conda_exists": Path(self._conda_path).is_file(),
        }

    def get_missing_deps(self) -> list[str]:
        """获取缺失的依赖。"""
        missing = []
        if not self._check_conda_env():
            missing.append(f"conda env '{self._conda_env}'")
        if not self._repo_path.is_dir():
            missing.append(f"PyTC repo at '{self._repo_path}'")
        return missing

    def get_install_guide(self) -> str:
        """获取安装指引。"""
        return (
            "PyTC installation guide:\n"
            "  1. git clone https://github.com/PytorchConnectomics/pytorch_connectomics.git\n"
            f"  2. cd pytorch_connectomics && python install.py --env-name {self._conda_env}\n"
            f"  3. conda activate {self._conda_env}\n"
            "  4. python scripts/main.py --demo  # verify installation"
        )

    def build_run_args(self, state: dict[str, Any]) -> dict[str, Any]:
        """从 AgentState 构建 PyTC 运行参数。"""
        args: dict[str, Any] = {
            "config": str(self._config_path),
            "tool_name": "pytc_predict",
        }
        parsed_task = state.get("parsed_task")
        task = getattr(parsed_task, "task", None) if parsed_task else None
        args["mode"] = _MODE_BY_TASK.get(task or "", "test")

        if args["mode"] == "test":
            checkpoint = state.get("checkpoint")
            if not checkpoint:
                checkpoint = self._find_latest_checkpoint()
                if checkpoint:
                    logger.info("Auto-detected checkpoint: %s", checkpoint)
            if checkpoint and Path(checkpoint).is_file():
                args["checkpoint"] = checkpoint
            else:
                logger.warning("No valid checkpoint found for inference mode")

        # OOM retry: degrade batch size
        steps = state.get("execution_steps", [])
        if steps and steps[-1].error_code == "OOM":
            args["batch_size_override"] = 2

        return args

    @staticmethod
    def _safe_mtime(p: Path) -> float:
        """安全获取文件修改时间，处理竞态和权限问题。"""
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    def _find_latest_checkpoint(self) -> str | None:
        """从 outputs 目录自动扫描最新 checkpoint。"""
        output_dir = PROJECT_ROOT / "outputs"
        if not output_dir.is_dir():
            return None

        ckpt_files = list(output_dir.rglob("*.ckpt"))
        if not ckpt_files:
            return None

        ckpt_files.sort(key=self._safe_mtime, reverse=True)

        # Prefer best checkpoint (non-last.ckpt)
        for f in ckpt_files:
            if "last" not in f.stem:
                return str(f)

        return str(ckpt_files[0])

    def _build_command(self, config: str, args: dict[str, Any]) -> list[str]:
        """构造 CLI 命令。"""
        cmd = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            str(self._repo_path / "scripts" / "main.py"),
            "--config",
            str(config),
        ]

        mode = args.get("mode", "train")
        cmd.extend(["--mode", mode])

        checkpoint = args.get("checkpoint")
        if checkpoint:
            cmd.extend(["--checkpoint", str(checkpoint)])

        # OOM 重试降级：当前未实现 batch_size 运行时覆写
        # TODO: 实现 config YAML 的 batch_size 运行时覆写（写临时配置文件）
        batch_size_override = args.get("batch_size_override")
        if batch_size_override is not None:
            logger.warning(
                "batch_size_override=%s requested but not implemented yet - "
                "PyTC CLI does not support --batch-size param. "
                "OOM retry will execute with original batch_size.",
                batch_size_override,
            )

        return cmd

    @property
    def supports_fine_tune(self) -> bool:
        """PyTC 支持微调。"""
        return True

    def fine_tune(self, train_args: dict[str, Any]) -> ToolResult:
        """使用预训练权重微调 PyTC 模型。

        通过 --checkpoint 参数加载预训练权重（非 resume），
        生成临时 finetune YAML 设置 ITERATION_RESTART: True。

        Args:
            train_args: 训练参数，支持以下 key:
                - config (str, optional): 基础 YAML 配置路径
                - pretrained_path (str, required): 预训练 checkpoint 路径
                - epochs (int, optional): 训练轮数覆盖
                - output_dir (str, optional): 输出目录

        Returns:
            ToolResult 错误信封，成功时 outputs 包含 checkpoint 路径。
        """
        pretrained_path = train_args.get("pretrained_path", "")
        if not pretrained_path:
            return ToolResult(
                exit_code=1,
                stderr="Missing required argument: 'pretrained_path'",
                error_code="CRASH",
                hints=["Provide pretrained_path for fine-tuning"],
            )

        base_config = train_args.get("config", str(self._config_path))
        finetune_config = self._generate_finetune_config(base_config, train_args)

        args: dict[str, Any] = {
            "mode": "train",
            "checkpoint": pretrained_path,
        }
        cmd = self._build_command(finetune_config, args)
        logger.info("Running PyTC fine-tune: %s", " ".join(cmd))

        # Build subprocess env
        env = {**os.environ}
        from em_recon_agent.defaults import PROJECT_ROOT

        env.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
        if "PYTHONWARNINGS" not in env:
            env["PYTHONWARNINGS"] = "ignore::FutureWarning"
        if "PYTORCH_CUDA_ALLOC_CONF" not in env and platform.system() == "Windows":
            env["PYTORCH_CUDA_ALLOC_CONF"] = (
                "max_split_size_mb:256,garbage_collection_threshold:0.8"
            )

        # GPU 前置检查
        gpu_ok, gpu_msg = _check_gpu_available()
        if not gpu_ok:
            logger.error("GPU pre-check failed: %s", gpu_msg)
            return ToolResult(
                exit_code=1,
                stderr=f"GPU pre-check failed: {gpu_msg}",
                error_code="CRASH",
                retryable=True,
                hints=["Wait for other GPU tasks to finish", "Check nvidia-smi"],
            )
        logger.info("GPU check: %s", gpu_msg)

        logger.info("PyTC fine-tune started (timeout=%ds)", self._timeout)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=self._repo_path,
            env=env,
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
        except KeyboardInterrupt:
            logger.warning("Interrupted by user, terminating PyTC fine-tune...")
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-2,
                stdout="".join(stdout_lines),
                stderr=f"{''.join(stderr_lines)}\nInterrupted by user (Ctrl+C)",
                error_code="CRASH",
                retryable=True,
                hints=["Re-run to resume from checkpoint"],
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-1,
                stdout="".join(stdout_lines),
                stderr=f"{''.join(stderr_lines)}\nPyTC fine-tune timed out after {self._timeout}s",
                error_code="TIMEOUT",
                retryable=True,
                hints=["Increase timeout", "Reduce training epochs"],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        # 解析输出 checkpoint
        output_dir = train_args.get("output_dir", "")
        checkpoint = ""
        if returncode == 0:
            checkpoint = self._find_finetune_checkpoint(finetune_config, output_dir)

        outputs: dict[str, Any] = {
            "config": finetune_config,
            "checkpoint": checkpoint,
        }

        # 清理临时配置文件（无论成功失败都清理）
        import contextlib

        with contextlib.suppress(OSError):
            os.unlink(finetune_config)

        return ToolResult(
            exit_code=returncode,
            stdout=stdout,
            stderr=stderr,
            outputs=outputs,
            retryable=retryable,
            error_code=error_code,
            hints=hints,
        )

    def _generate_finetune_config(self, base_config: str, train_args: dict[str, Any]) -> str:
        """生成微调专用 YAML 配置（临时文件）。

        基于 base_config 添加/覆盖：
        - SOLVER.ITERATION_RESTART: True（避免从旧 iteration 继续）
        - 可选覆盖 max_epochs
        """
        import tempfile

        try:
            with open(base_config) as f:
                cfg = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            cfg = {}

        # 注入 finetune 标志
        cfg.setdefault("SOLVER", {})
        if isinstance(cfg["SOLVER"], dict):
            cfg["SOLVER"]["ITERATION_RESTART"] = True

        # 覆盖 epochs（如果指定）
        epochs = train_args.get("epochs")
        if epochs is not None:
            cfg.setdefault("train", {}).setdefault("optimization", {})
            if isinstance(cfg.get("train", {}).get("optimization", {}), dict):
                cfg["train"]["optimization"]["max_epochs"] = epochs

        # 覆盖 save_path（如果指定 output_dir）
        output_dir = train_args.get("output_dir")
        if output_dir:
            cfg["save_path"] = output_dir

        # 写入临时文件
        with tempfile.NamedTemporaryFile(
            mode="w", suffix="_finetune.yaml", delete=False, prefix="pytc_"
        ) as tmp:
            yaml.dump(cfg, tmp, default_flow_style=False, allow_unicode=True)
            tmp_path = tmp.name
        logger.info("Generated finetune config: %s", tmp_path)
        return tmp_path

    def _find_finetune_checkpoint(self, config_path: str, output_dir: str) -> str:
        """查找微调产出的 checkpoint 文件。"""
        search_dir = Path(output_dir) if output_dir else None
        if search_dir is None:
            try:
                with open(config_path) as f:
                    cfg = yaml.safe_load(f) or {}
                save_path = cfg.get("save_path", "")
                search_dir = Path(save_path) if save_path else None
            except (OSError, yaml.YAMLError):
                pass

        if search_dir is None or not search_dir.is_dir():
            return ""

        # 查找最新 .ckpt 文件
        ckpt_files = sorted(search_dir.rglob("*.ckpt"), key=self._safe_mtime, reverse=True)
        return str(ckpt_files[0]) if ckpt_files else ""

    def _check_conda_env(self) -> bool:
        """检查 conda 环境是否存在。"""
        if not Path(self._conda_path).is_file():
            logger.warning("Conda not found at: %s", self._conda_path)
            return False

        try:
            result = subprocess.run(
                [self._conda_path, "env", "list", "--json"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return False

        # 简单检查环境名是否出现在输出中
        return self._conda_env in result.stdout
