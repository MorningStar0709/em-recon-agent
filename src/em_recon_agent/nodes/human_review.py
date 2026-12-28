"""Human-in-the-loop 节点：呈现评估结果，等待用户决策。

使用 LangGraph interrupt() 实现节点级中断/恢复。
设计为纯幂等（无 IO 副作用），interrupt 恢复时节点重新执行安全。
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.types import interrupt

from em_recon_agent.state import AgentState

logger = logging.getLogger(__name__)


def human_review_node(state: AgentState) -> dict[str, Any]:
    """人机协同节点：呈现评估结果，等待用户决策。

    interrupt() 暂停图执行，将评估信息呈现给客户端。
    恢复时返回用户选择: "accept" | "fine_tune" | "abort"
    """
    logger.info("entering human_review_node")

    eval_result = state.get("eval_result", {})

    # interrupt() 暂停图执行，将 eval_result 呈现给客户端
    # 恢复时返回用户选择
    user_decision = interrupt({
        "type": "quality_review",
        "metrics": eval_result.get("metrics", {}),
        "summary": eval_result.get("summary", ""),
        "options": ["accept", "fine_tune", "abort"],
    })

    logger.info("User decision: %s", user_decision)
    return {"user_decision": user_decision}


def route_after_human_review(state: AgentState) -> str:
    """路由条件：human_review 之后的条件边。"""
    decision = state.get("user_decision", "abort")
    if decision == "accept":
        return "presenter"
    elif decision == "fine_tune":
        return "trainer"
    # abort 也走 presenter（输出已有结果）
    return "presenter"
