"""环境管理 Node：检测环境 + 输出安装指引。

MVP 阶段只做检测 + 输出安装指引，不自动安装。
"""

from __future__ import annotations

import logging

from em_recon_agent.state import AgentState
from em_recon_agent.tools.factory import get_adapter

logger = logging.getLogger(__name__)


def env_manager_node(state: AgentState) -> dict:
    """环境管理 Node：检测运行环境是否就绪。"""
    logger.info("entering env_manager_node")

    tool_group = state.get("selected_tool_group", "")
    if not tool_group or tool_group == "none":
        logger.warning("No tool group selected, skipping env check")
        return {"env_status": "failed", "env_details": {"error": "No tool group"}}

    try:
        adapter = get_adapter(tool_group)
    except ValueError as e:
        logger.error("Failed to get adapter: %s", e)
        return {"env_status": "failed", "env_details": {"error": str(e)}}

    if adapter.check_env():
        logger.info("Environment ready for tool group: %s", tool_group)
        return {
            "env_status": "ready",
            "env_details": adapter.get_env_info(),
        }

    # MVP: 不自动安装，输出安装指引并终止
    logger.warning("Environment not ready for tool group: %s", tool_group)
    return {
        "env_status": "not_ready",
        "env_details": {
            "missing": adapter.get_missing_deps(),
            "install_guide": adapter.get_install_guide(),
        },
    }


def route_after_env(state: AgentState) -> str:
    """路由条件：env_manager 之后的条件边。"""
    if state.get("env_status") == "ready":
        return "executor"
    return "__end__"
