"""环境管理 Node 单元测试。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.nodes.env_manager import env_manager_node, route_after_env
from em_recon_agent.state import AgentState


@pytest.fixture
def mock_adapter_ready() -> MagicMock:
    """Mock 就绪的适配器。"""
    adapter = MagicMock()
    adapter.check_env.return_value = True
    adapter.get_env_info.return_value = {"adapter": "pytc", "repo_path": "/test"}
    return adapter


@pytest.fixture
def mock_adapter_not_ready() -> MagicMock:
    """Mock 未就绪的适配器。"""
    adapter = MagicMock()
    adapter.check_env.return_value = False
    adapter.get_missing_deps.return_value = ["conda env 'pytc'"]
    adapter.get_install_guide.return_value = "Install guide here"
    return adapter


class TestEnvManagerNode:
    """测试 env_manager_node 函数。"""

    def test_no_tool_group(self) -> None:
        """无工具组 → failed。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "messages": [],
        }
        result = env_manager_node(state)
        assert result["env_status"] == "failed"

    def test_tool_group_none(self) -> None:
        """工具组为 none → failed。"""
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "none",
            "messages": [],
        }
        result = env_manager_node(state)
        assert result["env_status"] == "failed"

    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_env_ready(self, mock_get_adapter: MagicMock, mock_adapter_ready: MagicMock) -> None:
        """环境就绪 → ready。"""
        mock_get_adapter.return_value = mock_adapter_ready
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "messages": [],
        }
        result = env_manager_node(state)
        assert result["env_status"] == "ready"
        assert "adapter" in result["env_details"]

    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_env_not_ready(
        self, mock_get_adapter: MagicMock, mock_adapter_not_ready: MagicMock
    ) -> None:
        """环境未就绪 → not_ready。"""
        mock_get_adapter.return_value = mock_adapter_not_ready
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "pytc_mito",
            "messages": [],
        }
        result = env_manager_node(state)
        assert result["env_status"] == "not_ready"
        assert "missing" in result["env_details"]
        assert "install_guide" in result["env_details"]

    @patch("em_recon_agent.nodes.env_manager.get_adapter")
    def test_unknown_tool_group(self, mock_get_adapter: MagicMock) -> None:
        """未知工具组 → failed。"""
        mock_get_adapter.side_effect = ValueError("Unknown tool group")
        state: AgentState = {
            "user_query": "test",
            "data_path": "/test",
            "selected_tool_group": "unknown_group",
            "messages": [],
        }
        result = env_manager_node(state)
        assert result["env_status"] == "failed"


class TestRouteAfterEnv:
    """测试 route_after_env 函数。"""

    def test_route_to_executor_when_ready(self) -> None:
        """env_status=ready → executor。"""
        state = {"env_status": "ready"}
        assert route_after_env(state) == "executor"

    def test_route_to_end_when_not_ready(self) -> None:
        """env_status=not_ready → __end__。"""
        state = {"env_status": "not_ready"}
        assert route_after_env(state) == "__end__"

    def test_route_to_end_when_failed(self) -> None:
        """env_status=failed → __end__。"""
        state = {"env_status": "failed"}
        assert route_after_env(state) == "__end__"

    def test_route_to_end_when_missing(self) -> None:
        """env_status 不存在 → __end__。"""
        state = {}
        assert route_after_env(state) == "__end__"
