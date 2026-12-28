"""State 定义 + 跨 Node 传递的数据结构"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, NotRequired, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator


@dataclass
class ParsedTask:
    """解析器输出的结构化任务描述"""

    structure: str  # "mitochondria" / "neuron" / "synapse"
    task: str  # "reconstruction" / "quantification" / "segmentation"
    has_labels: bool | None = None  # 有无训练标注
    unresolved: list[str] = field(default_factory=list)  # 无法解析的关键词
    tool_hint: str | None = None  # 工具偏好提示（如 "nnunet"、"pytc"）


@dataclass
class StepResult:
    """单次工具调用的结果"""

    tool: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)
    retryable: bool = False
    error_code: str | None = None
    hints: list[str] = field(default_factory=list)


@dataclass
class VerificationCheck:
    """单项验证检查"""

    name: str
    passed: bool
    detail: str = ""


@dataclass
class VerificationResult:
    """验证器输出"""

    status: str  # "pass" / "warn" / "fail"
    checks: list[VerificationCheck] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Planner Pydantic 模型
# ---------------------------------------------------------------------------

# 有效 tool_group 列表（与 tool_groups.yaml 同步）
_VALID_TOOL_GROUPS = {
    "pytc_mito",
    "nnunet_mito",
    "segneuron_neuron",
    "sam_general",
    "mitonet_mito",
}


class PlanStep(BaseModel):
    """单个执行步骤。"""

    action: str = Field(description="步骤动作: predict / train / convert / evaluate")
    tool_group: str = Field(description="目标工具组名称")
    mode: str = Field(default="inference", description="执行模式: inference / training / convert")
    params: dict[str, Any] = Field(default_factory=dict, description="步骤参数")
    depends_on: list[int] = Field(default_factory=list, description="依赖的步骤索引")

    @field_validator("tool_group")
    @classmethod
    def validate_tool_group(cls, v: str) -> str:
        if v not in _VALID_TOOL_GROUPS:
            raise ValueError(f"Unknown tool_group: '{v}'. Valid: {_VALID_TOOL_GROUPS}")
        return v


class ExecutionPlan(BaseModel):
    """Planner 输出的结构化执行计划。"""

    summary: str = Field(description="计划摘要")
    steps: list[PlanStep] = Field(description="执行步骤列表")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Planner 置信度")


class AgentState(TypedDict):
    """LangGraph 全局状态"""

    # 输入（由调用者提供）
    user_query: str
    data_path: str
    dry_run: NotRequired[bool]  # 干运行模式（跳过实际执行）
    checkpoint: NotRequired[str]  # 推理 checkpoint 路径（可选，未提供时自动检测最新 checkpoint）
    gt_path: NotRequired[str]  # GT 标注路径（可选，未提供时自动发现同级 Mito/Labels 目录）
    finetune_args: NotRequired[dict[str, Any]]  # 微调参数（由 human_review/CLI 注入）
    resolution: NotRequired[
        tuple[float, float, float]
    ]  # 体素物理尺寸 (z, y, x) nm，用于物理体积换算

    # 解析结果（parser 设置前不存在）
    parsed_task: NotRequired[ParsedTask]

    # 路由结果
    selected_tool_group: NotRequired[str]  # "pytc_mito" / "none"
    selected_tools: NotRequired[list[str]]

    # Planner 结果
    execution_plan: NotRequired[ExecutionPlan]
    planner_fallback: NotRequired[bool]  # True = 降级到规则层

    # 数据准备结果（data_prep 设置）
    data_format_detected: NotRequired[str]  # "hdf5" / "nifti" / "png_stack" / "unknown"
    data_converted: NotRequired[bool]
    conversion_plan: NotRequired[dict[str, Any]]
    converted_data_path: NotRequired[str]
    conversion_error: NotRequired[str]

    # 环境状态
    env_status: NotRequired[str]  # "ready" / "not_ready" / "failed"
    env_details: NotRequired[dict[str, Any]]

    # 执行状态
    execution_steps: NotRequired[list[StepResult]]
    current_step: NotRequired[int]

    # 验证结果
    verification: NotRequired[VerificationResult]

    # 评估结果（Evaluator 设置）
    eval_result: NotRequired[dict[str, Any]]  # EvalResult 序列化

    # 用户决策（Human-in-the-loop 设置）
    user_decision: NotRequired[str]  # "accept" / "fine_tune" / "abort"

    # 训练监测配置（CLI 注入）
    monitor_pct: NotRequired[float]  # 监测触发间隔（进度百分比，默认 0.10）
    monitor_mode: NotRequired[str]  # "smart" / "verbose" / "silent"
    auto_stop_threshold: NotRequired[float]  # LLM 建议停止的置信度阈值（默认 0.9）

    # 训练监测状态（trainer / training_review 设置）
    training_alert: NotRequired[dict[str, Any] | None]  # 训练异常告警（awaiting_decision/stopped）
    training_decision: NotRequired[str | None]  # 用户对告警的决策: "continue" / "stop"
    training_control_dir: NotRequired[str]  # 覆盖默认训练控制目录（测试用）

    # 后处理结果（quantification 任务专用）
    quantification_result: NotRequired[dict[str, Any]]

    # 结果呈现（Presenter 设置，segmentation/reconstruction 任务）
    presentation: NotRequired[dict[str, Any]]

    # 记忆闭环（Planner 检索注入 / memory_writer 写入）
    # memory_recall: RecallResult 序列化（query/total/confidence/block/cases）
    memory_recall: NotRequired[dict[str, Any]]
    memorized_case_id: NotRequired[str | None]  # memory_writer 写入的案例 id（可观测）

    # 消息（LangGraph 标准）
    messages: Annotated[list, add_messages]
