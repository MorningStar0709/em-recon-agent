"""路由器 Node：规则预筛 + LLM 精确选择。

MVP 阶段：
- 使用 ToolGroupRegistry 规则预筛
- 单个候选直接选择，多个候选选第一个（不调 LLM）
"""

from __future__ import annotations

import logging

from em_recon_agent.defaults import resolve_config_file
from em_recon_agent.state import AgentState, ParsedTask
from em_recon_agent.tool_groups.registry import ToolGroup, ToolGroupRegistry

logger = logging.getLogger(__name__)

# 默认配置文件路径（兼容保留常量名，安装后从包内解析）
_DEFAULT_CONFIG_PATH = resolve_config_file("tool_groups.yaml")


def _load_registry() -> ToolGroupRegistry:
    """加载工具分组注册表。"""
    config_path = _DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        logger.warning("Tool groups config not found: %s", config_path)
        return ToolGroupRegistry()
    return ToolGroupRegistry.load(config_path)


def _select_tool_group(
    candidates: list[ToolGroup],
    parsed_task: ParsedTask,
) -> str | None:
    """从候选工具组中选择。

    MVP 策略：
    - 0 候选 → None
    - 1 候选 → 直接选
    - 多候选 → 尝试用 tool_hint 精确匹配，无 hint 则选第一个

    Args:
        candidates: 候选工具组列表。
        parsed_task: 解析后的任务描述。

    Returns:
        选中的工具组名称，或 None。
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return str(candidates[0].name)

    # 多候选：尝试用 tool_hint 精确匹配
    hint = getattr(parsed_task, "tool_hint", None)
    if hint:
        for c in candidates:
            if c.name.startswith(f"{hint}_") or c.name == hint:
                logger.info(
                    "Multi-candidate resolved by tool_hint='%s' → %s",
                    hint,
                    c.name,
                )
                return str(c.name)

    # 兆底：选第一个
    logger.warning(
        "Multiple candidates for task(structure=%s): %s. Selecting first.",
        parsed_task.structure,
        [c.name for c in candidates],
    )
    return str(candidates[0].name)


def router_node(state: AgentState) -> dict:
    """路由器 Node：根据解析结果选择工具组。"""
    logger.info("entering router_node")

    parsed_task = state.get("parsed_task")
    if parsed_task is None:
        logger.error("No parsed_task in state, cannot route")
        return {"selected_tool_group": "none", "selected_tools": []}

    registry = _load_registry()
    candidates = registry.filter(parsed_task)

    # 兆底：结构未识别但有 tool_hint 时，直接按 hint 查找工具组
    if not candidates and parsed_task.tool_hint:
        for group in registry.groups:
            if (
                group.name.startswith(f"{parsed_task.tool_hint}_")
                or group.name == parsed_task.tool_hint
            ):
                # 仍需遵守标注过滤契约
                if parsed_task.has_labels is False and group.requires_training_data:
                    continue
                candidates = [group]
                logger.info(
                    "Fallback: tool_hint='%s' matched group '%s'",
                    parsed_task.tool_hint,
                    group.name,
                )
                break

    selected_name = _select_tool_group(candidates, parsed_task)

    if selected_name is None:
        logger.warning("No suitable tool group found for task: %s", parsed_task)
        return {"selected_tool_group": "none", "selected_tools": []}

    selected_group = registry.get(selected_name)
    if selected_group is None:
        logger.error("Selected group '%s' not found in registry", selected_name)
        return {"selected_tool_group": "none", "selected_tools": []}

    logger.info(
        "Selected tool group: %s (tools: %s)",
        selected_group.name,
        selected_group.tools,
    )

    return {
        "selected_tool_group": selected_group.name,
        "selected_tools": selected_group.tools,
    }


def route_after_routing(state: AgentState) -> str:
    """路由条件：router 之后的条件边。"""
    if state.get("selected_tool_group") in (None, "none", ""):
        return "__end__"
    return "planner"
