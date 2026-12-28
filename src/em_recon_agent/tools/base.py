"""ToolAdapter 基类 + ToolResult 错误信封 + 错误分类"""

from __future__ import annotations

import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from em_recon_agent.defaults import get_conda_env


@dataclass
class ToolResult:
    """工具执行结果（错误信封）"""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)
    retryable: bool = False
    error_code: str | None = None  # "OOM" / "EMPTY_OUTPUT" / "TIMEOUT" / "CRASH"
    hints: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0


@dataclass
class EvalResult:
    """程序化质量评估结果。"""

    metrics: dict[str, float] = field(default_factory=dict)  # {"dice": 0.85, "count": 55}
    needs_review: bool = False  # True = 需要用户确认
    summary: str = ""  # 人类可读摘要
    gt_available: bool = False  # 是否有 GT 对比


def classify_error(exit_code: int, stderr: str) -> tuple[str | None, bool, list[str]]:
    """根据退出码和 stderr 分类错误。

    Note:
        EMPTY_OUTPUT 检测需要调用者额外调用 check_empty_output()。

    Returns:
        (error_code, retryable, hints)
    """
    if exit_code == 0:
        return None, False, []

    stderr_lower = stderr.lower()

    # OOM
    if "cuda out of memory" in stderr_lower or "out of memory" in stderr_lower:
        return "OOM", True, ["Reduce batch size or patch size", "Use smaller input volume"]

    # Timeout
    if "timeout" in stderr_lower or "timeouterror" in stderr_lower:
        return "TIMEOUT", True, ["Increase timeout", "Reduce input size"]

    # Empty output — caller must check outputs dict
    # (handled at Node level, not here)

    # Generic crash
    return "CRASH", False, ["Check logs for details", "Verify input data format"]


class ToolAdapter(ABC):
    """工具适配器抽象基类"""

    def __init__(
        self,
        repo_path: str | Path,
        conda_env: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化适配器。

        Args:
            repo_path: 工具仓库路径。
            conda_env: conda 环境名称（默认从 .env 读取）。
            **kwargs: 子类扩展参数。
        """
        self._repo_path = Path(repo_path)
        self._conda_env = conda_env or get_conda_env()

    @property
    @abstractmethod
    def name(self) -> str:
        """适配器名称"""
        ...

    @abstractmethod
    def check_env(self) -> bool:
        """检查运行环境是否就绪"""
        ...

    @abstractmethod
    def run(self, args: dict[str, Any]) -> ToolResult:
        """执行工具调用"""
        ...

    def get_env_info(self) -> dict[str, Any]:
        """获取环境详情（可选覆盖）"""
        return {"adapter": self.name}

    def get_missing_deps(self) -> list[str]:
        """获取缺失的依赖列表（可选覆盖）"""
        return []

    def get_install_guide(self) -> str:
        """获取安装指引（可选覆盖）"""
        return f"Please install {self.name} dependencies manually."

    def cleanup_gpu(self) -> None:  # noqa: B027
        """模型执行后清理 GPU 资源（可选覆盖）。

        子进程模式（PyTC/nnUNet/SegNeuron/SAM/MitoNet）：进程退出即释放，默认 no-op。
        进程内模式（未来可能的 SAM Python API）：覆写此方法做
        del model; torch.cuda.empty_cache()。
        """

    @property
    def required_format(self) -> str:
        """adapter 声明需要的数据格式。

        返回:
            "hdf5" | "nifti" | "tiff_stack" | "png_stack" | "any"
            默认 "any" 表示不挑格式。
        """
        return "any"

    def build_run_args(self, state: dict[str, Any]) -> dict[str, Any]:
        """从 AgentState 构建运行参数（可选覆盖）。

        默认实现返回空 dict，子类按需覆盖。
        职责：adapter 自行决定从 state 提取哪些参数。
        """
        return {}

    def evaluate(self, outputs: dict[str, Any], gt_path: str | None = None) -> EvalResult:
        """程序化质量评估。子类覆盖以提供领域指标。

        默认返回 needs_review=False（自动通过），避免阻塞流程。
        子类应覆盖此方法提供实际评估逻辑。
        """
        return EvalResult(needs_review=False, summary="No evaluation implemented for this adapter")

    def fine_tune(self, train_args: dict[str, Any]) -> ToolResult:
        """用户授权的模型微调。默认不支持。"""
        return ToolResult(
            exit_code=1,
            stderr=f"{self.name}: fine-tuning not supported",
            error_code="CRASH",
            retryable=False,
            hints=["This adapter does not support fine-tuning"],
        )

    @property
    def supports_fine_tune(self) -> bool:
        """是否支持微调。"""
        return False

    def fine_tune_async(
        self,
        train_args: dict[str, Any],
        control_dir: Path,
    ) -> subprocess.Popen | None:
        """启动异步微调子进程（可选覆盖）。

        默认返回 None = 不支持异步，trainer 回退到同步 fine_tune()。

        覆盖要求：
        - 返回已启动的 Popen 句柄（非阻塞）；启动失败（环境缺失/可执行文件
          不存在等）应返回 None，不得抛异常——trainer 将回退同步 fine_tune()
        - 子进程 stdout/stderr 必须重定向到文件，禁止使用 subprocess.PIPE
          （监测期间无人排空管道，缓冲写满后子进程阻塞 → 监测循环死锁）
        - 子进程按 training_metrics_protocol 约定向 control_dir 写
          metrics.jsonl（每 epoch 一行）/ status.json（至少每 60 秒刷新一次
          作为存活心跳，长 epoch 期间也须周期更新，否则被误判失联）
        - 子进程在 epoch 边界响应 control_dir 下的 stop.flag / pause.flag

        Args:
            train_args: 训练参数。
            control_dir: 控制目录（metrics/状态/信号文件所在）。
        """
        return None


# Pattern for detecting empty output errors
# Requires whitespace before value to avoid false positives
_EMPTY_OUTPUT_PATTERN = re.compile(
    r"\boutput\s+(?:is\s+)?(?:empty|missing|not found)\b",
    re.IGNORECASE,
)


def check_empty_output(outputs: dict[str, Any]) -> tuple[str | None, bool, list[str]]:
    """检查输出是否为空（补充 classify_error）。

    Returns:
        (error_code, retryable, hints) — 如果输出正常返回 (None, False, [])
    """
    for key, value in outputs.items():
        if isinstance(value, str) and (not value or _EMPTY_OUTPUT_PATTERN.search(value)):
            return "EMPTY_OUTPUT", True, [f"Output '{key}' is empty or missing"]
    return None, False, []
