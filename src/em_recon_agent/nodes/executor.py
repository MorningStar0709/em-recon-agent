"""执行器 Node：调用 CLI + 返回结构化 ToolResult。

MVP 阶段：
- 根据 selected_tool_group 获取适配器
- 委托 adapter.build_run_args(state) 构建运行参数
- 遍历 selected_tools 列表，对每个工具调用 adapter.run()
- 将结果转换为 StepResult 存入 execution_steps
"""

from __future__ import annotations

import logging
from typing import Any

from em_recon_agent.state import AgentState, StepResult
from em_recon_agent.tools.base import ToolAdapter, ToolResult
from em_recon_agent.tools.factory import get_adapter

logger = logging.getLogger(__name__)


def _run_adapter_safe(adapter: ToolAdapter, run_args: dict[str, Any]) -> ToolResult:
    """安全调用适配器，捕获未预期的异常。"""
    try:
        result = adapter.run(run_args)
        assert isinstance(result, ToolResult), f"Expected ToolResult, got {type(result)}"
        return result
    except Exception as e:
        logger.exception("Adapter '%s' raised unexpected error: %s", adapter.name, e)
        return ToolResult(
            exit_code=1,
            stderr=str(e),
            error_code="CRASH",
            retryable=False,
            hints=[f"Adapter '{adapter.name}' crashed: {type(e).__name__}"],
        )


def executor_node(state: AgentState) -> dict:
    """执行器 Node：按 selected_tools 列表依次调用工具。"""
    logger.info("entering executor_node")

    tool_group = state.get("selected_tool_group", "")
    if not tool_group or tool_group == "none":
        logger.error("No tool group selected, cannot execute")
        return {
            "execution_steps": [],
            "current_step": 0,
        }

    try:
        adapter = get_adapter(tool_group)
    except ValueError as e:
        logger.error("Failed to get adapter: %s", e)
        # 返回错误 step，让下游能追踪失败原因
        error_step = StepResult(
            tool=tool_group,
            exit_code=1,
            error_code="CRASH",
            stderr=str(e),
            retryable=False,
            hints=[f"Unknown tool group: '{tool_group}'"],
        )
        return {
            "execution_steps": [error_step],
            "current_step": 1,
        }

    # 遍历 selected_tools 列表
    selected_tools = state.get("selected_tools", [])
    if not selected_tools:
        logger.warning("No tools in selected_tools, using default run")
        selected_tools = ["default"]

    # 干运行模式：跳过实际执行，返回模拟成功结果
    if state.get("dry_run"):
        logger.info("DRY-RUN mode: skipping actual execution")
        dry_steps = [
            StepResult(
                tool=tool_name,
                exit_code=0,
                stdout="[dry-run] skipped",
                outputs={"dry_run": True},
            )
            for tool_name in selected_tools
        ]
        return {"execution_steps": dry_steps, "current_step": len(dry_steps)}

    # 委托 adapter 构建参数（基础参数，循环内复制避免共享可变 dict）
    run_args_base = adapter.build_run_args(dict(state))
    steps = list(state.get("execution_steps", []))

    for tool_name in selected_tools:
        run_args = {**run_args_base, "tool_name": tool_name}
        logger.info("Running tool '%s' with args: %s", tool_name, run_args)

        result = _run_adapter_safe(adapter, run_args)
        try:
            adapter.cleanup_gpu()  # GPU 资源守卫：确保显存释放
        except Exception as e:
            logger.warning("cleanup_gpu() failed for '%s' (non-fatal): %s", adapter.name, e)

        step = StepResult(
            tool=tool_name,
            exit_code=result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            outputs=result.outputs,
            retryable=result.retryable,
            error_code=result.error_code,
            hints=result.hints,
        )
        steps.append(step)

        logger.info(
            "Tool '%s' completed: exit_code=%d, error_code=%s",
            tool_name,
            result.exit_code,
            result.error_code,
        )

        # 如果失败，停止执行后续工具
        if result.exit_code != 0:
            logger.warning("Tool '%s' failed, stopping execution", tool_name)
            break

    return {
        "execution_steps": steps,
        "current_step": len(steps),
    }
