"""执行器 Node 单元测试。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.nodes.executor import _run_adapter_safe, executor_node
from em_recon_agent.state import AgentState, ParsedTask, StepResult
from em_recon_agent.tools.base import ToolResult


@pytest.fixture
def mock_adapter_success() -> MagicMock:
    """Mock 成功的适配器。"""
    adapter = MagicMock()
    adapter.name = "pytc"
    adapter.build_run_args.return_value = {
        "config": "/test/config.yaml",
        "mode": "test",
        "tool_name": "pytc_predict",
    }
    adapter.run.return_value = ToolResult(
        exit_code=0,
        stdout="Success",
        stderr="",
        outputs={"config": "/test/config.yaml"},
        retryable=False,
        error_code=None,
        hints=[],
    )
    return adapter


@pytest.fixture
def mock_adapter_failure() -> MagicMock:
    """Mock 失败的适配器。"""
    adapter = MagicMock()
    adapter.name = "pytc"
    adapter.build_run_args.return_value = {"config": "/test/config.yaml"}
    adapter.run.return_value = ToolResult(
        exit_code=1,
        stdout="",
        stderr="Error occurred",
        outputs={},
        retryable=False,
        error_code="CRASH",
        hints=["Check logs"],
    )
    return adapter


class TestRunAdapterSafe:
    """测试 _run_adapter_safe 函数。"""

    def test_normal_execution(self, mock_adapter_success: MagicMock) -> None:
        """正常执行 → 返回结果。"""
        result = _run_adapter_safe(mock_adapter_success, {"config": "/test"})
        assert result.exit_code == 0

    def test_exception_caught(self) -> None:
        """异常 → 返回 CRASH ToolResult。"""
        adapter = MagicMock()
        adapter.name = "pytc"
        adapter.run.side_effect = FileNotFoundError("conda not found")
        result = _run_adapter_safe(adapter, {"config": "/test"})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert "conda not found" in result.stderr


class TestExecutorNode:
    """测试 executor_node 函数。"""

    def test_no_tool_group(self) -> None:
        """无工具组 → 空结果。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "messages": [],
        }
        result = executor_node(state)
        assert result["execution_steps"] == []
        assert result["current_step"] == 0

    def test_tool_group_none(self) -> None:
        """工具组为 none → 空结果。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "none",
            "messages": [],
        }
        result = executor_node(state)
        assert result["execution_steps"] == []

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_successful_execution(
        self, mock_get_adapter: MagicMock, mock_adapter_success: MagicMock
    ) -> None:
        """成功执行 → StepResult 正确。"""
        mock_get_adapter.return_value = mock_adapter_success
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "messages": [],
        }
        result = executor_node(state)
        assert len(result["execution_steps"]) == 1
        assert result["current_step"] == 1

        step = result["execution_steps"][0]
        assert isinstance(step, StepResult)
        assert step.exit_code == 0
        assert step.tool == "pytc_predict"

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_multiple_tools_iteration(
        self, mock_get_adapter: MagicMock, mock_adapter_success: MagicMock
    ) -> None:
        """多工具遍历 → 每个工具都执行。"""
        mock_get_adapter.return_value = mock_adapter_success
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict", "pytc_decode", "pytc_evaluate"],
            "messages": [],
        }
        result = executor_node(state)
        assert len(result["execution_steps"]) == 3
        assert result["current_step"] == 3
        assert result["execution_steps"][0].tool == "pytc_predict"
        assert result["execution_steps"][1].tool == "pytc_decode"
        assert result["execution_steps"][2].tool == "pytc_evaluate"

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_failed_execution_stops(
        self, mock_get_adapter: MagicMock, mock_adapter_failure: MagicMock
    ) -> None:
        """失败执行 → 停止后续工具。"""
        mock_get_adapter.return_value = mock_adapter_failure
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict", "pytc_decode"],
            "messages": [],
        }
        result = executor_node(state)
        # 第一个工具失败后停止
        assert len(result["execution_steps"]) == 1
        step = result["execution_steps"][0]
        assert step.exit_code == 1
        assert step.error_code == "CRASH"

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_unknown_tool_group_returns_error_step(self, mock_get_adapter: MagicMock) -> None:
        """未知工具组 → 返回错误 step。"""
        mock_get_adapter.side_effect = ValueError("Unknown tool group")
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "unknown",
            "messages": [],
        }
        result = executor_node(state)
        assert len(result["execution_steps"]) == 1
        step = result["execution_steps"][0]
        assert step.exit_code == 1
        assert step.error_code == "CRASH"
        assert "Unknown tool group" in step.stderr

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_adapter_exception_caught(self, mock_get_adapter: MagicMock) -> None:
        """适配器异常 → 捕获并返回 CRASH。"""
        adapter = MagicMock()
        adapter.name = "pytc"
        adapter.build_run_args.return_value = {}
        adapter.run.side_effect = FileNotFoundError("conda not found")
        mock_get_adapter.return_value = adapter

        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "messages": [],
        }
        result = executor_node(state)
        assert len(result["execution_steps"]) == 1
        step = result["execution_steps"][0]
        assert step.exit_code == 1
        assert step.error_code == "CRASH"
        assert "conda not found" in step.stderr

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_no_selected_tools_uses_default(
        self, mock_get_adapter: MagicMock, mock_adapter_success: MagicMock
    ) -> None:
        """无 selected_tools → 使用 default。"""
        mock_get_adapter.return_value = mock_adapter_success
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "messages": [],
        }
        result = executor_node(state)
        assert len(result["execution_steps"]) == 1
        assert result["execution_steps"][0].tool == "default"

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_dry_run_skips_execution(
        self, mock_get_adapter: MagicMock, mock_adapter_success: MagicMock
    ) -> None:
        """dry_run=True → 跳过实际执行，返回模拟结果。"""
        mock_get_adapter.return_value = mock_adapter_success
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict", "pytc_decode"],
            "dry_run": True,
            "messages": [],
        }
        result = executor_node(state)
        # 应返回 2 个 dry-run steps
        assert len(result["execution_steps"]) == 2
        assert result["current_step"] == 2
        # 每个 step 应是模拟成功
        for step in result["execution_steps"]:
            assert step.exit_code == 0
            assert "[dry-run]" in step.stdout
        # 适配器不应被调用
        mock_adapter_success.run.assert_not_called()

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_build_run_args_called(
        self, mock_get_adapter: MagicMock, mock_adapter_success: MagicMock
    ) -> None:
        """executor 应调用 adapter.build_run_args(state)。"""
        mock_get_adapter.return_value = mock_adapter_success
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict"],
            "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
            "messages": [],
        }
        executor_node(state)
        mock_adapter_success.build_run_args.assert_called_once_with(state)

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_cleanup_gpu_called_after_each_step(
        self, mock_get_adapter: MagicMock, mock_adapter_success: MagicMock
    ) -> None:
        """cleanup_gpu 应在每步执行后调用。"""
        mock_get_adapter.return_value = mock_adapter_success
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict", "pytc_decode", "pytc_evaluate"],
            "messages": [],
        }
        executor_node(state)
        assert mock_adapter_success.cleanup_gpu.call_count == 3

    @patch("em_recon_agent.nodes.executor.get_adapter")
    def test_cleanup_gpu_called_even_on_failure(
        self, mock_get_adapter: MagicMock, mock_adapter_failure: MagicMock
    ) -> None:
        """cleanup_gpu 应在失败时也被调用。"""
        mock_get_adapter.return_value = mock_adapter_failure
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "selected_tools": ["pytc_predict", "pytc_decode"],
            "messages": [],
        }
        executor_node(state)
        # 第一个工具失败后停止，但 cleanup 仍应被调用 1 次
        assert mock_adapter_failure.cleanup_gpu.call_count == 1
