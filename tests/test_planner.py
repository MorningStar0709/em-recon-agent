"""Planner Node 测试。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from em_recon_agent.memory.schema import NS_EPISODIC, RunCase, TaskProfile
from em_recon_agent.memory.store import build_memory_store
from em_recon_agent.nodes.planner import planner_node
from em_recon_agent.state import AgentState, ExecutionPlan, ParsedTask, PlanStep

KEYWORDS = [
    "nnunet",
    "mitonet",
    "训练",
    "失败",
    "微调",
    "dice",
    "线粒体",
    "数据",
    "分割",
    "模型",
    "复盘",
    "报告",
    "排查",
    "修复",
    "验证",
]
_WEIGHTS = {"失败": 3.0}
FAKE_DIMS = 16


def fake_embed(texts: list[str]) -> list[list[float]]:
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        v = [(_WEIGHTS.get(kw, 1.0) if kw in low else 0.0) for kw in KEYWORDS]
        v.append(0.0)
        if not any(v):
            v[FAKE_DIMS - 1] = 1.0
        vecs.append(v)
    return vecs


def _seed_store(tmp_path) -> object:
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    case = RunCase(
        case_id="run-seed",
        task_profile=TaskProfile(type="segmentation", modality="nifti", target_structure="mito"),
        config={"model": "nnunet"},
        metrics={"dice": 0.87},
    )
    store.put(NS_EPISODIC, case.case_id, case.to_store_item())
    return store


def test_planner_with_mock_llm() -> None:
    """Mock LLM 返回 ExecutionPlan。"""
    mock_plan = ExecutionPlan(
        summary="使用 PyTC 推理",
        steps=[PlanStep(action="predict", tool_group="pytc_mito", mode="inference")],
    )

    state: AgentState = {
        "user_query": "重建线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
        "selected_tool_group": "pytc_mito",
        "selected_tools": ["pytc_predict"],
        "messages": [],
    }

    with patch("em_recon_agent.nodes.planner.create_chat_model") as mock_factory:
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value.invoke.return_value = mock_plan
        mock_factory.return_value = mock_llm

        result = planner_node(state)
        assert result.get("execution_plan") is not None
        assert result["execution_plan"].steps[0].tool_group == "pytc_mito"


def test_planner_fallback_on_llm_failure() -> None:
    """LLM 失败时静默降级，使用规则层结果。"""
    state: AgentState = {
        "user_query": "重建线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
        "selected_tool_group": "pytc_mito",
        "selected_tools": ["pytc_predict"],
        "messages": [],
    }

    with patch("em_recon_agent.nodes.planner.create_chat_model") as mock_factory:
        mock_factory.return_value = None  # API Key 缺失

        result = planner_node(state)
        # 降级：使用规则层已选结果
        plan = result.get("execution_plan")
        assert plan is not None
        assert plan.steps[0].tool_group == "pytc_mito"
        assert result.get("planner_fallback") is True


def test_planner_dry_run() -> None:
    """dry-run 模式下不调用 LLM。"""
    state: AgentState = {
        "user_query": "重建线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
        "selected_tool_group": "pytc_mito",
        "selected_tools": ["pytc_predict"],
        "dry_run": True,
        "messages": [],
    }

    result = planner_node(state)
    plan = result.get("execution_plan")
    assert plan is not None
    assert result.get("planner_fallback") is True  # dry-run 视为降级


def test_planner_injects_recall_into_state(tmp_path, monkeypatch) -> None:
    """非 dry-run：检索预灌案例并写入 memory_recall（LLM 降级路径也携带）"""
    store = _seed_store(tmp_path)
    monkeypatch.setattr("em_recon_agent.nodes.planner.build_memory_store", lambda **kw: store)
    monkeypatch.setattr("em_recon_agent.nodes.planner.create_embed_fn", lambda: fake_embed)
    monkeypatch.setattr("em_recon_agent.nodes.planner.create_chat_model", lambda: None)
    state: AgentState = {
        "user_query": "nnunet 分割线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="segmentation"),
        "selected_tool_group": "nnunet_mito",
        "selected_tools": ["nnunet_predict"],
        "messages": [],
    }
    result = planner_node(state)
    assert result.get("execution_plan") is not None  # 降级计划仍在
    recall = result.get("memory_recall")
    assert recall is not None
    assert recall["total"] >= 1
    assert recall["cases"]  # 召回到预灌案例


def test_planner_recall_failure_is_silent(tmp_path, monkeypatch) -> None:
    """检索失败（store 构建抛异常）→ 静默降级，计划仍正常产出"""

    def _boom(**kwargs):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr("em_recon_agent.nodes.planner.build_memory_store", _boom)
    monkeypatch.setattr("em_recon_agent.nodes.planner.create_chat_model", lambda: None)
    state: AgentState = {
        "user_query": "重建线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="segmentation"),
        "selected_tool_group": "pytc_mito",
        "selected_tools": ["pytc_predict"],
        "messages": [],
    }
    result = planner_node(state)  # 不应抛异常
    assert result.get("execution_plan") is not None
    assert result.get("memory_recall") is None


def test_planner_dry_run_skips_recall(tmp_path, monkeypatch) -> None:
    """dry-run 不触发检索（不构建 store）"""
    called: list = []
    monkeypatch.setattr(
        "em_recon_agent.nodes.planner.build_memory_store", lambda **kw: called.append(1)
    )
    state: AgentState = {
        "user_query": "重建线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="segmentation"),
        "selected_tool_group": "pytc_mito",
        "selected_tools": ["pytc_predict"],
        "dry_run": True,
        "messages": [],
    }
    result = planner_node(state)
    assert result.get("memory_recall") is None
    assert called == []  # store 未被构建
