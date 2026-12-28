"""nodes/memory_writer.py 单元测试：终端写入 RunCase（store 指向 tmp，KV 模式零网络）"""

import pytest

from em_recon_agent.memory.schema import NS_EPISODIC, RunCase
from em_recon_agent.memory.store import build_memory_store
from em_recon_agent.nodes.memory_writer import memory_writer_node
from em_recon_agent.state import (
    AgentState,
    ExecutionPlan,
    ParsedTask,
    PlanStep,
    StepResult,
    VerificationResult,
)


@pytest.fixture
def mem_db(tmp_path, monkeypatch):
    """把记忆库指向 tmp（KV 模式，create_embed_fn→None 避免加载 bge）"""
    db = str(tmp_path / "mem.sqlite")
    monkeypatch.setenv("EM_MEMORY_DB", db)
    monkeypatch.setattr("em_recon_agent.nodes.memory_writer.create_embed_fn", lambda: None)
    return db


def _read_episodic(db: str) -> list:
    store = build_memory_store(db)  # 显式路径，KV only
    try:
        return store.search(NS_EPISODIC, limit=100)
    finally:
        store.conn.close()


def _base_state(**overrides) -> AgentState:
    state: AgentState = {
        "user_query": "重建线粒体",
        "data_path": "./data/test",
        "parsed_task": ParsedTask(structure="mitochondria", task="segmentation"),
        "selected_tool_group": "mitonet_mito",
        "execution_plan": ExecutionPlan(
            summary="推理", steps=[PlanStep(action="predict", tool_group="mitonet_mito")]
        ),
        "verification": VerificationResult(status="pass"),
        "messages": [],
    }
    state.update(overrides)
    return state


def test_writer_memorizes_success_run(mem_db) -> None:
    state = _base_state(
        execution_steps=[StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "x.h5"})],
        eval_result={"metrics": {"dice": 0.87}, "needs_review": False},
        user_decision="accept",
    )
    result = memory_writer_node(state)
    assert result["memorized_case_id"] is not None
    items = _read_episodic(mem_db)
    assert len(items) == 1
    case = RunCase.from_store_item(items[0].value)
    assert case.metrics["dice"] == 0.87
    assert case.task_profile.target_structure == "mitochondria"
    assert case.review["decision"] == "accept"


def test_writer_memorizes_failure_run(mem_db) -> None:
    """失败案例同样记"""
    state = _base_state(
        execution_steps=[
            StepResult(
                tool="mitonet",
                exit_code=1,
                error_code="OOM",
                hints=["Reduce patch size"],
                stderr="CUDA out of memory",
            )
        ],
        eval_result={"metrics": {}, "needs_review": True},
        verification=VerificationResult(status="fail"),
    )
    result = memory_writer_node(state)
    assert result["memorized_case_id"] is not None
    case = RunCase.from_store_item(_read_episodic(mem_db)[0].value)
    assert case.errors[0]["type"] == "OOM"
    assert case.errors[0]["hints"] == ["Reduce patch size"]


def test_writer_skips_no_signal(mem_db) -> None:
    """有执行但无指标无错误 → 不入库"""
    state = _base_state(
        execution_steps=[StepResult(tool="mitonet", exit_code=0)],
        eval_result={"metrics": {}, "needs_review": False},
    )
    result = memory_writer_node(state)
    assert result["memorized_case_id"] is None
    assert _read_episodic(mem_db) == []


def test_writer_skips_dry_run(mem_db) -> None:
    state = _base_state(dry_run=True)
    result = memory_writer_node(state)
    assert result["memorized_case_id"] is None
    assert _read_episodic(mem_db) == []


def test_writer_swallows_store_error(mem_db, monkeypatch) -> None:
    """store 构建失败 → 返回 memorized_case_id=None，绝不 raise（best-effort）"""

    def _boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr("em_recon_agent.nodes.memory_writer.build_memory_store", _boom)
    state = _base_state(
        execution_steps=[StepResult(tool="mitonet", exit_code=0)],
        eval_result={"metrics": {"dice": 0.8}, "needs_review": False},
    )
    result = memory_writer_node(state)  # 不应抛异常
    assert result["memorized_case_id"] is None
