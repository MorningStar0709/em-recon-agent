"""Planner Pydantic 模型测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from em_recon_agent.state import ExecutionPlan, PlanStep


def test_plan_step_creation() -> None:
    """PlanStep 可正常创建。"""
    step = PlanStep(
        action="predict",
        tool_group="pytc_mito",
        mode="inference",
        params={"config": "lucchi_pp.yaml"},
    )
    assert step.action == "predict"
    assert step.tool_group == "pytc_mito"


def test_execution_plan_creation() -> None:
    """ExecutionPlan 可正常创建。"""
    plan = ExecutionPlan(
        summary="使用 PyTC 进行线粒体推理",
        steps=[
            PlanStep(action="predict", tool_group="pytc_mito", mode="inference"),
        ],
    )
    assert len(plan.steps) == 1
    assert plan.summary != ""


def test_execution_plan_from_json() -> None:
    """LLM 输出的 JSON 应能解析为 ExecutionPlan。"""
    json_data = {
        "summary": "测试计划",
        "steps": [
            {"action": "predict", "tool_group": "nnunet_mito", "mode": "predict"},
        ],
    }
    plan = ExecutionPlan.model_validate(json_data)
    assert plan.steps[0].tool_group == "nnunet_mito"


def test_invalid_tool_group_rejected() -> None:
    """无效 tool_group 应被校验拒绝。"""
    with pytest.raises(ValidationError):
        PlanStep(action="predict", tool_group="nonexistent_tool", mode="inference")
