"""Training Review 节点：训练异常告警，等待用户决策。

与 human_review 相同的纯幂等设计（无 IO 副作用），interrupt 恢复时节点重新执行安全。
trainer 节点检测到训练异常时先写 pause.flag 暂停训练，再路由到本节点。
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.types import interrupt

from em_recon_agent.state import AgentState

logger = logging.getLogger(__name__)


def training_review_node(state: AgentState) -> dict[str, Any]:
    """训练告警节点：呈现监测 verdict，等待用户决策。

    恢复时返回用户选择: "continue" | "stop"
    """
    logger.info("entering training_review_node")

    alert = state.get("training_alert") or {}

    user_decision = interrupt(
        {
            "type": "training_alert",
            "verdict": alert,
            "metrics": alert.get("metrics_snapshot", {}),
            "summary": alert.get("reasoning", "训练监测发现异常"),
            "options": ["continue", "stop"],
        }
    )

    logger.info("Training decision: %s", user_decision)
    return {"training_decision": user_decision}
