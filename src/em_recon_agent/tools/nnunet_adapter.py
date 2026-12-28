"""nnUNet v2 CLI 适配器。

封装 nnUNet v2 的三阶段 CLI（plan_and_preprocess → train → predict），
提供环境检测和结构化执行能力。

CLI 格式 (via _nnunet_cli_wrapper.py):
    wrapper preprocess -d DATASET_ID [--verify_dataset_integrity]
    wrapper train DATASET_ID CONFIG FOLD [--max_num_epochs N]
    wrapper predict -i INPUT -o OUTPUT -d DATASET_ID -c CONFIG -f FOLD

环境变量:
    nnUNet_raw, nnUNet_preprocessed, nnUNet_results

依赖:
    - conda 环境 `myenv` (含 nnunetv2)
    - nnUNet 数据目录结构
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

from em_recon_agent.defaults import get_conda_env, get_conda_path, resolve_config_file
from em_recon_agent.tools.base import ToolAdapter, ToolResult, classify_error

logger = logging.getLogger(__name__)

_DEFAULT_CONDA_ENV = get_conda_env()
_DEFAULT_TIMEOUT = 7200  # 2 hours

# nnUNet 必需的三个环境变量
_NNUNET_ENV_VARS = ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")

# nnUNet mode mapping by task type
_NNUNET_MODE_BY_TASK: dict[str, str] = {
    "segmentation": "train",
    "reconstruction": "predict",
    "quantification": "predict",
}


class NnUNetAdapter(ToolAdapter):
    """nnUNet v2 CLI 适配器。"""

    def __init__(
        self,
        repo_path: str | Path,
        conda_env: str = _DEFAULT_CONDA_ENV,
        conda_path: str | None = None,
        data_root: str | Path | None = None,
        timeout: int = _DEFAULT_TIMEOUT,
    ) -> None:
        """初始化 nnUNet 适配器。

        Args:
            repo_path: 工具仓库路径（nnUNet 数据根目录）。
            conda_env: conda 环境名称。
            conda_path: conda.bat 路径。
            data_root: nnUNet 数据根目录（含 nnUNet_raw/preprocessed/results）。
                若为 None 则使用 repo_path。
            timeout: 子进程超时秒数。
        """
        self._repo_path = Path(repo_path)
        self._conda_env = conda_env
        self._conda_path = conda_path or get_conda_path()
        self._data_root = Path(data_root) if data_root else self._repo_path
        self._timeout = timeout

    @property
    def name(self) -> str:
        return "nnunet"

    @property
    def required_format(self) -> str:
        """nnUNet 需要 NIfTI 格式数据。"""
        return "nifti"

    def check_env(self) -> bool:
        """检查 nnUNet 运行环境是否就绪。

        检查项:
            1. conda 环境是否存在
            2. wrapper 脚本是否可访问

        注意: nnUNet 环境变量 (nnUNet_raw 等) 不在此检查，
        因为 _inject_nnunet_env 会在子进程启动时自动设置默认值。
        """
        if not self._check_conda_env():
            logger.warning("Conda env '%s' not found", self._conda_env)
            return False

        if not Path(self._WRAPPER).is_file():
            logger.warning("Wrapper script not found: %s", self._WRAPPER)
            return False

        return True

    def run(self, args: dict[str, Any]) -> ToolResult:
        """执行 nnUNet CLI。

        Args:
            args: 命令参数，支持以下 key:
                - mode (str, required): "preprocess" | "train" | "predict"
                - dataset_id (str, required): 数据集 ID (如 "001")
                - input_folder (str, predict 必需): 输入文件夹
                - output_folder (str, predict 必需): 输出文件夹
                - trainer (str, train/predict 可选): trainer class，默认 "nnUNetTrainer"
                - config (str, train/predict 可选): 网络配置，默认 "3d_fullres"
                - fold (int, train/predict 可选): fold 编号，默认 0
                - max_num_epochs (int, train 可选): 最大训练轮数
                - verify (bool, preprocess 可选): 是否验证数据集完整性

        Returns:
            ToolResult 错误信封。
        """
        mode = args.get("mode")
        if not mode:
            return ToolResult(
                exit_code=1,
                stderr="Missing required argument: 'mode'",
                error_code="CRASH",
                hints=["Provide mode in args: 'preprocess', 'train', or 'predict'"],
            )

        dataset_id = args.get("dataset_id")
        if not dataset_id:
            return ToolResult(
                exit_code=1,
                stderr="Missing required argument: 'dataset_id'",
                error_code="CRASH",
                hints=["Provide dataset_id in args: {'dataset_id': '001'}"],
            )

        # predict 模式额外校验
        if mode == "predict" and (not args.get("input_folder") or not args.get("output_folder")):
            return ToolResult(
                exit_code=1,
                stderr=(
                    "Missing required argument: 'input_folder' and 'output_folder' for predict mode"
                ),
                error_code="CRASH",
                hints=["Provide input_folder and output_folder in args"],
            )

        cmd = self._build_command(mode, dataset_id, args)
        logger.info("Running nnUNet %s: %s", mode, " ".join(cmd))

        # 构造子进程环境变量：继承父进程 + 注入 nnUNet 环境变量
        env = {**os.environ}
        self._inject_nnunet_env(env)

        # Windows CUDA 内存配置
        if "PYTORCH_CUDA_ALLOC_CONF" not in env and platform.system() == "Windows":
            env["PYTORCH_CUDA_ALLOC_CONF"] = (
                "max_split_size_mb:256,garbage_collection_threshold:0.8"
            )

        logger.info("nnUNet %s started (timeout=%ds)", mode, self._timeout)

        # 确保 cwd 存在（Popen 在 cwd 不存在时抛 FileNotFoundError）
        cwd = self._data_root
        cwd.mkdir(parents=True, exist_ok=True)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cwd),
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
            logger.warning("Interrupted by user, terminating nnUNet process...")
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
                hints=["Re-run to resume from checkpoint (nnUNet auto-saves)"],
            )
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
            return ToolResult(
                exit_code=-1,
                stdout="".join(stdout_lines),
                stderr=f"{''.join(stderr_lines)}\nnnUNet timed out after {self._timeout}s",
                error_code="TIMEOUT",
                retryable=True,
                hints=[
                    "Increase timeout parameter",
                    "Reduce input volume size",
                    "Use fewer epochs for training",
                ],
            )

        t_out.join()
        t_err.join()
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)

        error_code, retryable, hints = classify_error(returncode, stderr)

        outputs: dict[str, Any] = {"mode": mode, "dataset_id": dataset_id}

        # 收集 predict 输出路径
        if mode == "predict" and returncode == 0:
            output_folder = args.get("output_folder")
            if output_folder:
                outputs["output_folder"] = str(output_folder)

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
            "data_root": str(self._data_root),
            "conda_env": self._conda_env,
            "conda_path": self._conda_path,
            "nnunet_env_vars": {v: os.environ.get(v, "") for v in _NNUNET_ENV_VARS},
        }

    def get_missing_deps(self) -> list[str]:
        """获取缺失的依赖。"""
        missing = []
        if not self._check_conda_env():
            missing.append(f"conda env '{self._conda_env}'")
        missing_vars = [v for v in _NNUNET_ENV_VARS if not os.environ.get(v)]
        if missing_vars:
            missing.append(f"nnUNet env vars: {missing_vars}")
        return missing

    def get_install_guide(self) -> str:
        """获取安装指引。"""
        return (
            "nnUNet v2 installation guide:\n"
            f"  1. conda activate {self._conda_env}\n"
            "  2. pip install nnunetv2\n"
            "  3. Set environment variables:\n"
            f"     set nnUNet_raw={self._data_root / 'nnUNet_raw'}\n"
            f"     set nnUNet_preprocessed={self._data_root / 'nnUNet_preprocessed'}\n"
            f"     set nnUNet_results={self._data_root / 'nnUNet_results'}"
        )

    def build_run_args(self, state: dict[str, Any]) -> dict[str, Any]:
        """从 AgentState 构建 nnUNet 运行参数。

        运行参数从 configs/nnunet_lucchi.yaml 读取，避免硬编码。
        """
        cfg = self._load_dataset_config()

        parsed_task = state.get("parsed_task")
        task = getattr(parsed_task, "task", None) if parsed_task else None
        mode = _NNUNET_MODE_BY_TASK.get(task or "", "predict")

        dataset_name = cfg.get("dataset_name", "Dataset001_Mito")
        args: dict[str, Any] = {
            "mode": mode,
            "dataset_id": cfg.get("dataset_id", "001"),
            "config": cfg.get("config", "3d_fullres"),
            "fold": cfg.get("fold", "all"),
            "trainer": cfg.get("trainer", "nnUNetTrainer"),
        }

        if mode == "predict":
            args["input_folder"] = str(self._data_root / "nnUNet_raw" / dataset_name / "imagesTs")
            args["output_folder"] = str(
                self._data_root / "nnUNet_results" / dataset_name / "predictions_ts"
            )

        return args

    # nnUNet CLI wrapper 脚本路径（解决 console_scripts 不在 PATH 的问题）
    _WRAPPER = str(Path(__file__).resolve().parent.parent / "scripts" / "_nnunet_cli_wrapper.py")

    # 数据集配置文件路径
    _CONFIG_PATH = str(resolve_config_file("nnunet_lucchi.yaml"))

    def _load_dataset_config(self) -> dict[str, Any]:
        """加载数据集 YAML 配置。

        读取 configs/nnunet_lucchi.yaml，返回配置 dict。
        文件不存在、解析失败或格式非 dict 时返回空 dict（回退到默认值）。
        """
        try:
            with open(self._CONFIG_PATH) as f:
                data = yaml.safe_load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, yaml.YAMLError) as e:
            logger.warning("Failed to load dataset config %s: %s", self._CONFIG_PATH, e)
            return {}

    def _build_command(self, mode: str, dataset_id: str, args: dict[str, Any]) -> list[str]:
        """构造 nnUNet CLI 命令。

        通过 _nnunet_cli_wrapper.py 调用 nnUNet 入口点，
        避免依赖 console_scripts 是否在 PATH 上。

        Args:
            mode: "preprocess" | "train" | "predict"。
            dataset_id: 数据集 ID。
            args: 额外参数。

        Returns:
            命令列表。
        """
        base = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            self._WRAPPER,
            mode,
        ]

        if mode == "preprocess":
            cmd = base + ["-d", dataset_id]
            if args.get("verify", False):
                cmd.append("--verify_dataset_integrity")
            return cmd

        if mode == "train":
            config = args.get("config", "3d_fullres")
            fold = args.get("fold", 0)
            trainer = args.get("trainer", "nnUNetTrainer")
            cmd = base + [
                dataset_id,
                config,
                str(fold),
                "-tr",
                trainer,
            ]
            max_epochs = args.get("max_num_epochs")
            if max_epochs is not None:
                cmd.extend(["--max_num_epochs", str(max_epochs)])
            return cmd

        if mode == "predict":
            input_folder = args.get("input_folder", "")
            output_folder = args.get("output_folder", "")
            config = args.get("config", "3d_fullres")
            fold = args.get("fold", 0)
            trainer = args.get("trainer", "nnUNetTrainer")
            cmd = base + [
                "-i",
                str(input_folder),
                "-o",
                str(output_folder),
                "-d",
                dataset_id,
                "-c",
                config,
                "-f",
                str(fold),
                "-tr",
                trainer,
            ]
            return cmd

        # 未知 mode — 不应到达此处（run() 已校验）
        raise ValueError(f"Unknown mode: '{mode}'. Expected: preprocess, train, predict")

    def _inject_nnunet_env(self, env: dict[str, str]) -> None:
        """将 nnUNet 环境变量注入子进程 env（仅当未设置时）。"""
        defaults = {
            "nnUNet_raw": str(self._data_root / "nnUNet_raw"),
            "nnUNet_preprocessed": str(self._data_root / "nnUNet_preprocessed"),
            "nnUNet_results": str(self._data_root / "nnUNet_results"),
        }
        for key, default_val in defaults.items():
            if key not in env or not env[key]:
                env[key] = default_val

        # 默认使用包内 Trainer；显式相对路径以当前工作目录为基准。
        cfg = self._load_dataset_config()
        configured_dir = cfg.get("ext_trainer_dir")
        if configured_dir:
            ext_trainer_dir = Path(configured_dir).expanduser()
            if not ext_trainer_dir.is_absolute():
                ext_trainer_dir = Path.cwd() / ext_trainer_dir
        else:
            ext_trainer_dir = Path(__file__).resolve().parent.parent / "nnunet_ext_trainers"
        if "nnUNet_extTrainer" not in env or not env["nnUNet_extTrainer"]:
            env["nnUNet_extTrainer"] = str(ext_trainer_dir.resolve())

    @property
    def supports_fine_tune(self) -> bool:
        """nnUNet 支持微调。"""
        return True

    def fine_tune(self, train_args: dict[str, Any]) -> ToolResult:
        """使用预训练权重微调 nnUNet 模型。

        通过 -pretrained_weights 参数加载预训练 encoder 权重，
        自动跳过分割头（segmentation layers）。

        Args:
            train_args: 训练参数，支持以下 key:
                - dataset_id (str, required): 数据集 ID
                - pretrained_path (str, required): 预训练权重路径 (.pth)
                - config (str, optional): 网络配置，默认 "3d_fullres"
                - fold (int, optional): fold 编号，默认 0
                - trainer (str, optional): 自定义 Trainer 类名
                - max_num_epochs (int, optional): 最大训练轮数

        Returns:
            ToolResult 错误信封，成功时 outputs 包含 checkpoint 路径。
        """
        dataset_id = train_args.get("dataset_id", "")
        pretrained_path = train_args.get("pretrained_path", "")
        if not dataset_id:
            return ToolResult(
                exit_code=1,
                stderr="Missing required argument: 'dataset_id'",
                error_code="CRASH",
                hints=["Provide dataset_id for fine-tuning"],
            )
        if not pretrained_path:
            return ToolResult(
                exit_code=1,
                stderr="Missing required argument: 'pretrained_path'",
                error_code="CRASH",
                hints=["Provide pretrained_path for fine-tuning"],
            )

        cmd = self._build_finetune_command(dataset_id, pretrained_path, train_args)
        logger.info("Running nnUNet fine-tune: %s", " ".join(cmd))

        # 构造子进程环境变量
        env = {**os.environ}
        self._inject_nnunet_env(env)
        if "PYTORCH_CUDA_ALLOC_CONF" not in env and platform.system() == "Windows":
            env["PYTORCH_CUDA_ALLOC_CONF"] = (
                "max_split_size_mb:256,garbage_collection_threshold:0.8"
            )

        logger.info("nnUNet fine-tune started (timeout=%ds)", self._timeout)

        cwd = self._data_root
        cwd.mkdir(parents=True, exist_ok=True)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cwd),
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
            logger.warning("Interrupted by user, terminating nnUNet fine-tune...")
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
                hints=["Re-run to resume from checkpoint (nnUNet auto-saves)"],
            )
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
                    f"nnUNet fine-tune timed out after {self._timeout}s"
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

        # 解析输出 checkpoint 路径
        checkpoint = ""
        if returncode == 0:
            checkpoint = self._find_finetune_checkpoint(dataset_id, train_args)

        outputs: dict[str, Any] = {
            "dataset_id": dataset_id,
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

    def _build_finetune_command(
        self, dataset_id: str, pretrained_path: str, train_args: dict[str, Any]
    ) -> list[str]:
        """构造 nnUNet 微调命令。"""
        cfg = self._load_dataset_config()
        config = train_args.get("config", cfg.get("config", "3d_fullres"))
        fold = train_args.get("fold", cfg.get("fold", 0))
        trainer = train_args.get("trainer", cfg.get("trainer", "nnUNetTrainer"))

        cmd = [
            self._conda_path,
            "run",
            "--no-capture-output",
            "-n",
            self._conda_env,
            "python",
            self._WRAPPER,
            "train",
            dataset_id,
            config,
            str(fold),
            "-tr",
            trainer,
            "-pretrained_weights",
            str(pretrained_path),
        ]

        max_epochs = train_args.get("max_num_epochs")
        if max_epochs is not None:
            cmd.extend(["--max_num_epochs", str(max_epochs)])

        return cmd

    def _find_finetune_checkpoint(self, dataset_id: str, train_args: dict[str, Any]) -> str:
        """查找微调产出的 checkpoint 文件。

        nnUNet 输出路径格式:
            nnUNet_results/DatasetXXX/Trainer__Plans__CONFIG/fold_N/checkpoint_final.pth
        """
        cfg = self._load_dataset_config()
        dataset_name = cfg.get("dataset_name", f"Dataset{dataset_id}_Mito")
        trainer = train_args.get("trainer", cfg.get("trainer", "nnUNetTrainer"))
        plans = cfg.get("plans", "nnUNetPlans")
        config = train_args.get("config", cfg.get("config", "3d_fullres"))
        fold = train_args.get("fold", cfg.get("fold", 0))

        # 构建预期路径
        trainer_dir = f"{trainer}__{plans}__{config}"
        results_dir = self._data_root / "nnUNet_results" / dataset_name / trainer_dir
        fold_dir = results_dir / f"fold_{fold}"

        # 优先查找 checkpoint_final.pth
        final_ckpt = fold_dir / "checkpoint_final.pth"
        if final_ckpt.is_file():
            return str(final_ckpt)

        # 回退：查找 fold 目录下任何 .pth 文件
        if fold_dir.is_dir():
            pth_files = sorted(
                fold_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            if pth_files:
                return str(pth_files[0])

        return ""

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
