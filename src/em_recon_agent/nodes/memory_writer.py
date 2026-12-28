"""Memory Writer Node：终端漏斗单点写入 RunCase（best-effort，失败绝不阻断主流程）

设计：
- 置于 presenter 之后（所有真正执行过的 run 必经此节点）
- 从 state 已聚合的结果组装 RunCase：task_profile/config/metrics/errors/review/quality
- 失败案例同样记（errors 来自 ToolResult 错误信封 error_code+hints）
- 全 try/except：任何异常返回 memorized_case_id=None，绝不 raise
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from em_recon_agent.memory import curator
from em_recon_agent.memory.embeddings import create_embed_fn, embed_dims_from_env
from em_recon_agent.memory.schema import TaskProfile
from em_recon_agent.memory.store import build_memory_store
from em_recon_agent.state import AgentState

logger = logging.getLogger(__name__)


def _make_case_id(state: AgentState) -> str:
    tg = state.get("selected_tool_group", "none")
    return f"run-{datetime.now():%Y%m%d-%H%M%S}-{tg}"


def _extract(state: AgentState) -> dict[str, Any]:
    """从 state 已聚合的结果提取 RunCase 六段式原始字段"""
    pt = state.get("parsed_task")
    profile = TaskProfile(
        type=getattr(pt, "task", "unknown") if pt else "unknown",
        modality=state.get("data_format_detected", "unknown"),
        target_structure=getattr(pt, "structure", "unknown") if pt else "unknown",
    )
    plan = state.get("execution_plan")
    config = dict(plan.steps[0].params) if plan and plan.steps else {}
    config.setdefault("model", state.get("selected_tool_group", ""))

    eval_result = state.get("eval_result", {})
    metrics = eval_result.get("metrics", {}) if isinstance(eval_result, dict) else {}

    steps = state.get("execution_steps", [])
    errors = [
        {"type": s.error_code, "phase": s.tool, "hints": s.hints, "stderr": s.stderr[:500]}
        for s in steps
        if s.error_code
    ]

    verification = state.get("verification")
    v_status = verification.status if verification else None
    review = {"decision": state.get("user_decision", "auto")}
    quality = {"verification": v_status, "needs_review": eval_result.get("needs_review")}
    return {
        "profile": profile,
        "config": config,
        "metrics": metrics,
        "errors": errors,
        "review": review,
        "quality": quality,
        "has_execution": bool(steps),
    }


def memory_writer_node(state: AgentState) -> dict[str, Any]:
    """终端写入节点：组装 RunCase → 质量门控 → 写入 episodic 库。"""
    logger.info("entering memory_writer_node")
    if state.get("dry_run", False):
        return {"memorized_case_id": None}
    try:
        d = _extract(state)
        ok, reason = curator.should_memorize(
            has_execution=d["has_execution"],
            metrics=d["metrics"],
            errors=d["errors"],
            decision=d["review"].get("decision", "auto"),
        )
        if not ok:
            logger.info("Skip memorize: %s", reason)
            return {"memorized_case_id": None}
        case = curator.build_run_case(
            case_id=_make_case_id(state),
            task_profile=d["profile"],
            config=d["config"],
            metrics=d["metrics"],
            errors=d["errors"],
            review=d["review"],
            quality=d["quality"],
        )
        embed_fn = create_embed_fn()
        store = build_memory_store(
            embed_fn=embed_fn, dims=embed_dims_from_env() if embed_fn else None
        )
        try:
            case_id = curator.memorize(store, case)
        finally:
            store.conn.close()
        return {"memorized_case_id": case_id}
    except Exception as e:  # best-effort：绝不阻断主流程
        logger.warning("memory_writer failed (ignored): %s", e)
        return {"memorized_case_id": None}
