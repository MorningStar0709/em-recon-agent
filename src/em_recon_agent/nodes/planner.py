"""Planner Node：LLM 任务规划 + 规则层降级兜底。"""

from __future__ import annotations

import json
import logging
from typing import Any

from em_recon_agent.llm import create_chat_model
from em_recon_agent.memory import recall as memory_recall
from em_recon_agent.memory.embeddings import create_embed_fn, embed_dims_from_env
from em_recon_agent.memory.store import build_memory_store
from em_recon_agent.state import AgentState, ExecutionPlan, PlanStep

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
你是一个生物医学图像分析任务的规划器。

根据用户查询和已选工具组，生成结构化的执行计划。

可用工具组：
- pytc_mito: PyTorch Connectomics 线粒体分割（HDF5 输入）
- nnunet_mito: nnUNet 线粒体分割（NIfTI 输入，需训练数据）
- segneuron_neuron: SegNeuron 神经元分割（TIFF 输入）
- sam_general: SAM 通用分割（TIFF 输入，全自动）
- mitonet_mito: MitoNet 线粒体分割（TIFF 输入）

支持任务类型：
- segmentation: 语义/实例分割
- quantification: 目标计数与统计
- reconstruction: 3D 重建

规则：
1. 始终使用已选工具组（selected_tool_group），不要推荐其他工具
2. action 只能是: predict / train / convert / evaluate
3. 简单任务只需 1 步，复杂任务可拆多步
4. 如果用户提供了数据路径，考虑数据格式兼容性

输出格式（JSON）：
{
  "summary": "计划摘要",
  "steps": [
    {
      "action": "predict",
      "tool_group": "工具组名称",
      "mode": "inference",
      "params": {},
      "depends_on": []
    }
  ],
  "confidence": 1.0
}

仅输出 JSON，不要输出其他内容。
"""


def _build_fallback_plan(state: AgentState) -> ExecutionPlan:
    """规则层降级：基于 Router 已选结果构建最小计划。"""
    tool_group = state.get("selected_tool_group", "none")
    tools = state.get("selected_tools", [])

    if tool_group in (None, "none", ""):
        return ExecutionPlan(summary="无可用工具组", steps=[])

    step = PlanStep(
        action="predict",
        tool_group=tool_group,
        mode="inference",
        params={"tools": tools},
    )
    return ExecutionPlan(
        summary=f"[规则层降级] 使用 {tool_group}",
        steps=[step],
        confidence=0.5,
    )


def _parse_plan_from_text(text: str) -> ExecutionPlan:
    """从 LLM 文本响应中解析 ExecutionPlan。

    处理 LLM 可能输出的 markdown 代码块或纯 JSON。
    """
    text = text.strip()
    # 移除 markdown 代码块标记
    if text.startswith("```"):
        lines = text.split("\n")
        # 移除首尾的 ``` 行
        lines = [line for line in lines if not line.strip().startswith("```")]
        text = "\n".join(lines)

    data = json.loads(text)
    return ExecutionPlan(**data)


def _recall_for_state(state: AgentState) -> dict[str, Any] | None:
    """检索相似历史案例（best-effort）。返回可序列化的 RecallResult dict 或 None。

    冷启动门控与中性参谋格式化由 memory.recall 负责；此处仅做 state→query 映射与异常吞咽。
    """
    try:
        pt = state.get("parsed_task")
        query = " ".join(
            filter(
                None,
                [
                    getattr(pt, "task", "") if pt else "",
                    getattr(pt, "structure", "") if pt else "",
                    state.get("selected_tool_group", ""),
                    state.get("user_query", ""),
                ],
            )
        )
        embed_fn = create_embed_fn()
        store = build_memory_store(
            embed_fn=embed_fn, dims=embed_dims_from_env() if embed_fn else None
        )
        try:
            result = memory_recall.recall_cases(store, query, top_k=3)
        finally:
            store.conn.close()
        return {
            "query": result.query,
            "total": result.total,
            "confidence": result.confidence,
            "block": memory_recall.format_recall_block(result),
            "cases": [c.to_store_item() for c in result.cases],
        }
    except Exception as e:  # best-effort：检索失败不影响规划
        logger.warning("recall skipped (ignored): %s", e)
        return None


def planner_node(state: AgentState) -> dict[str, Any]:
    """Planner Node：LLM 规划 + 降级兜底 + 历史案例检索注入。"""
    logger.info("entering planner_node")

    dry_run = state.get("dry_run", False)

    # dry-run 模式：不调 LLM、不检索，直接降级
    if dry_run:
        logger.info("DRY-RUN: skipping LLM call, using fallback plan")
        return {
            "execution_plan": _build_fallback_plan(state),
            "planner_fallback": True,
        }

    # 历史案例检索（best-effort，所有非 dry-run 路径都携带 memory_recall）
    recalled = _recall_for_state(state)
    recall_block = recalled.get("block", "") if recalled else ""

    # 调用 LLM（整个链路在 try/except 内，确保任何异常都能降级）
    try:
        llm = create_chat_model()
        if llm is None:
            logger.warning("LLM not available, falling back to rule layer")
            return {
                "execution_plan": _build_fallback_plan(state),
                "planner_fallback": True,
                "memory_recall": recalled,
            }

        user_msg = (
            f"用户查询: {state.get('user_query', '')}\n"
            f"数据路径: {state.get('data_path', '')}\n"
            f"已选工具组: {state.get('selected_tool_group', '')}\n"
            f"已选工具: {state.get('selected_tools', [])}\n"
            f"检测到的数据格式: {state.get('data_format_detected', 'unknown')}\n"
        )
        if recall_block:
            user_msg = f"{user_msg}\n{recall_block}\n"

        # 部分 OpenAI 兼容 API 不支持 response_format，使用纯文本调用 + 手动解析 JSON
        response = llm.invoke(
            [
                ("system", _SYSTEM_PROMPT),
                ("human", user_msg),
            ]
        )

        # 提取文本内容（AIMessage.content 可能是 str 或 list）
        content = response.content
        if isinstance(content, list):
            # 多部分响应，取文本部分
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )

        logger.info("LLM raw response:\n%s", content)
        plan = _parse_plan_from_text(content)

        if not isinstance(plan, ExecutionPlan):
            raise TypeError(f"Expected ExecutionPlan, got {type(plan)}")

        logger.info("Planner success: %s", plan.summary)
        return {
            "execution_plan": plan,
            "planner_fallback": False,
            "memory_recall": recalled,
        }

    except Exception as e:
        logger.warning("Planner failed (%s), falling back to rule layer", e)
        return {
            "execution_plan": _build_fallback_plan(state),
            "planner_fallback": True,
            "memory_recall": recalled,
        }
