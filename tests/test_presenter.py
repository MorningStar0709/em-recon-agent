"""测试 Presenter 节点。"""

from __future__ import annotations

from em_recon_agent.nodes.presenter import postprocess_node, presenter_node
from em_recon_agent.state import AgentState, ParsedTask, StepResult


def _make_state(**overrides) -> AgentState:
    """构建最小化 AgentState。"""
    base: AgentState = {
        "user_query": "test",
        "data_path": "/data/test",
        "messages": [],
    }
    base.update(overrides)
    return base


class TestPresenterNode:
    """presenter_node 基本行为。"""

    def test_quantification_task_routes_correctly(self) -> None:
        parsed = ParsedTask(structure="mitochondria", task="quantification")
        state = _make_state(parsed_task=parsed)
        result = presenter_node(state)
        # quantification 任务会尝试查找预测文件
        assert "quantification_result" in result or result == {}

    def test_segmentation_task_returns_presentation(self) -> None:
        parsed = ParsedTask(structure="mitochondria", task="segmentation")
        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "/out"})
        state = _make_state(parsed_task=parsed, execution_steps=[step])
        result = presenter_node(state)
        assert "presentation" in result
        assert result["presentation"]["type"] == "segmentation"

    def test_reconstruction_task_returns_presentation(self) -> None:
        parsed = ParsedTask(structure="neuron", task="reconstruction")
        step = StepResult(tool="segneuron", exit_code=0, outputs={"output_path": "/out"})
        state = _make_state(parsed_task=parsed, execution_steps=[step])
        result = presenter_node(state)
        assert "presentation" in result
        assert result["presentation"]["type"] == "reconstruction"

    def test_unknown_task_returns_empty(self) -> None:
        parsed = ParsedTask(structure="unknown", task="unknown")
        state = _make_state(parsed_task=parsed)
        result = presenter_node(state)
        assert result == {}

    def test_no_parsed_task_returns_empty(self) -> None:
        state = _make_state()
        result = presenter_node(state)
        assert result == {}


class TestBackwardCompatibility:
    """向后兼容别名验证。"""

    def test_postprocess_node_is_presenter_node(self) -> None:
        assert postprocess_node is presenter_node


class TestMemoryExperience:
    """记忆闭环：中性参谋历史经验区块呈现。"""

    def test_presenter_includes_experience_block(self) -> None:
        parsed = ParsedTask(structure="mitochondria", task="segmentation")
        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "/out"})
        block = "历史经验参考：\n成功经验（参照基准）:\n  ✅ [nnunet] → dice=0.87"
        recall = {"block": block, "total": 1}
        state = _make_state(parsed_task=parsed, execution_steps=[step], memory_recall=recall)
        result = presenter_node(state)
        assert "memory_experience" in result
        assert "历史经验参考" in result["memory_experience"]

    def test_presenter_no_recall_no_block(self) -> None:
        parsed = ParsedTask(structure="mitochondria", task="segmentation")
        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "/out"})
        state = _make_state(parsed_task=parsed, execution_steps=[step])
        result = presenter_node(state)
        assert "memory_experience" not in result

    def test_presenter_empty_block_no_block(self) -> None:
        """block 为空（如 confidence=none）→ 不呈现"""
        parsed = ParsedTask(structure="mitochondria", task="segmentation")
        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "/out"})
        state = _make_state(parsed_task=parsed, execution_steps=[step], memory_recall={"block": ""})
        result = presenter_node(state)
        assert "memory_experience" not in result
