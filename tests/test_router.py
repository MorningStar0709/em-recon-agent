"""路由器 Node 单元测试。"""

from __future__ import annotations

import pytest

from em_recon_agent.nodes.router import (
    _select_tool_group,
    route_after_routing,
    router_node,
)
from em_recon_agent.state import ParsedTask
from em_recon_agent.tool_groups.registry import ToolGroup, ToolGroupRegistry


@pytest.fixture
def mock_registry() -> ToolGroupRegistry:
    """创建测试用注册表。"""
    groups = [
        ToolGroup(
            name="pytc_mito",
            description="PyTC 线粒体推理",
            target_structure="mitochondria",
            requires_training_data=False,
            tools=["pytc_predict"],
            env_name="pytc",
        ),
    ]
    return ToolGroupRegistry(groups)


# ── _select_tool_group() 测试 ──────────────────────────────────────────


class TestSelectToolGroup:
    """测试工具组选择逻辑。"""

    def test_no_candidates(self) -> None:
        """无候选 → None。"""
        task = ParsedTask(structure="unknown", task="unknown")
        assert _select_tool_group([], task) is None

    def test_single_candidate(self, mock_registry: ToolGroupRegistry) -> None:
        """单候选 → 直接选。"""
        task = ParsedTask(structure="mitochondria", task="reconstruction")
        candidates = mock_registry.filter(task)
        assert len(candidates) == 1
        result = _select_tool_group(candidates, task)
        assert result == "pytc_mito"

    def test_multiple_candidates_selects_first(self) -> None:
        """多候选无 hint → 选第一个。"""
        groups = [
            ToolGroup("group_a", "", "mitochondria", False),
            ToolGroup("group_b", "", "mitochondria", False),
        ]
        task = ParsedTask(structure="mitochondria", task="reconstruction")
        result = _select_tool_group(groups, task)
        assert result == "group_a"

    def test_router_hint_resolves_multi_candidate(self) -> None:
        """多候选时 tool_hint 应决定最终选择"""
        groups = [
            ToolGroup("pytc_mito", "", "mitochondria", False),
            ToolGroup("nnunet_mito", "", "mitochondria", True),
        ]
        task = ParsedTask(structure="mitochondria", task="reconstruction", tool_hint="nnunet")
        result = _select_tool_group(groups, task)
        assert result == "nnunet_mito"

    def test_router_hint_no_match_falls_back(self) -> None:
        """tool_hint 无匹配时兆底选第一个"""
        groups = [
            ToolGroup("group_a", "", "mitochondria", False),
            ToolGroup("group_b", "", "mitochondria", False),
        ]
        task = ParsedTask(structure="mitochondria", task="reconstruction", tool_hint="nonexistent")
        result = _select_tool_group(groups, task)
        assert result == "group_a"

    def test_router_hint_segneuron(self) -> None:
        """多候选时 tool_hint='segneuron' 应选择 segneuron_neuron"""
        groups = [
            ToolGroup("segneuron_neuron", "", "neuron", True),
            ToolGroup("sam_general", "", "*", False),
        ]
        task = ParsedTask(structure="neuron", task="segmentation", tool_hint="segneuron")
        result = _select_tool_group(groups, task)
        assert result == "segneuron_neuron"

    def test_router_hint_sam(self) -> None:
        """单候选 sam_general → 直接选择"""
        groups = [
            ToolGroup("sam_general", "", "*", False),
        ]
        task = ParsedTask(structure="unknown", task="segmentation", tool_hint="sam")
        result = _select_tool_group(groups, task)
        assert result == "sam_general"

    def test_router_hint_mitonet(self) -> None:
        """多候选时 tool_hint='mitonet' 应选择 mitonet_mito"""
        groups = [
            ToolGroup("pytc_mito", "", "mitochondria", False),
            ToolGroup("nnunet_mito", "", "mitochondria", True),
            ToolGroup("mitonet_mito", "", "mitochondria", False),
            ToolGroup("sam_general", "", "*", False),
        ]
        task = ParsedTask(structure="mitochondria", task="reconstruction", tool_hint="mitonet")
        result = _select_tool_group(groups, task)
        assert result == "mitonet_mito"


# ── router_node() 测试 ─────────────────────────────────────────────────


class TestRouterNode:
    """测试 router_node 函数。"""

    def test_node_no_parsed_task(self) -> None:
        """无 parsed_task → none。"""
        state = {"user_query": "test", "data_path": "/test", "messages": []}
        result = router_node(state)
        assert result["selected_tool_group"] == "none"
        assert result["selected_tools"] == []

    def test_node_with_parsed_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """有 parsed_task → 选择工具组。"""
        # Mock _load_registry 返回测试注册表
        groups = [
            ToolGroup(
                name="pytc_mito",
                description="test",
                target_structure="mitochondria",
                requires_training_data=False,
                tools=["pytc_predict"],
                env_name="pytc",
            ),
        ]
        mock_registry = ToolGroupRegistry(groups)

        from em_recon_agent.nodes import router

        monkeypatch.setattr(router, "_load_registry", lambda: mock_registry)

        state = {
            "user_query": "重建线粒体",
            "data_path": "/test",
            "parsed_task": ParsedTask(structure="mitochondria", task="reconstruction"),
            "messages": [],
        }
        result = router_node(state)
        assert result["selected_tool_group"] == "pytc_mito"
        assert "pytc_predict" in result["selected_tools"]

    def test_node_unknown_structure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """unknown 结构 → none。"""
        from em_recon_agent.nodes import router

        monkeypatch.setattr(router, "_load_registry", lambda: ToolGroupRegistry())

        state = {
            "user_query": "test",
            "data_path": "/test",
            "parsed_task": ParsedTask(structure="unknown", task="unknown"),
            "messages": [],
        }
        result = router_node(state)
        assert result["selected_tool_group"] == "none"

    def test_node_fallback_tool_hint_sam(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """structure=unknown + tool_hint='sam' → fallback 匹配 sam_general。"""
        groups = [
            ToolGroup("sam_general", "", "*", False, ["sam_segment"]),
            ToolGroup("pytc_mito", "", "mitochondria", False, ["pytc_predict"]),
        ]
        mock_registry = ToolGroupRegistry(groups)

        from em_recon_agent.nodes import router

        monkeypatch.setattr(router, "_load_registry", lambda: mock_registry)

        state = {
            "user_query": "用SAM分割",
            "data_path": "/test",
            "parsed_task": ParsedTask(structure="unknown", task="segmentation", tool_hint="sam"),
            "messages": [],
        }
        result = router_node(state)
        assert result["selected_tool_group"] == "sam_general"

    def test_node_fallback_respects_labels_filter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """fallback 应遵守 has_labels=False 过滤。"""
        groups = [
            ToolGroup("segneuron_neuron", "", "neuron", True, ["segneuron_predict"]),
        ]
        mock_registry = ToolGroupRegistry(groups)

        from em_recon_agent.nodes import router

        monkeypatch.setattr(router, "_load_registry", lambda: mock_registry)

        state = {
            "user_query": "用segneuron分割，没有标注数据",
            "data_path": "/test",
            "parsed_task": ParsedTask(
                structure="unknown",
                task="segmentation",
                has_labels=False,
                tool_hint="segneuron",
            ),
            "messages": [],
        }
        result = router_node(state)
        # has_labels=False 排除 requires_training_data=True 的组
        assert result["selected_tool_group"] == "none"


# ── route_after_routing() 测试 ─────────────────────────────────────────


class TestRouteAfterRouting:
    """测试路由条件函数。"""

    def test_route_to_end_when_none(self) -> None:
        """selected_tool_group=none → __end__。"""
        state = {"selected_tool_group": "none"}
        assert route_after_routing(state) == "__end__"

    def test_route_to_end_when_empty(self) -> None:
        """selected_tool_group="" → __end__。"""
        state = {"selected_tool_group": ""}
        assert route_after_routing(state) == "__end__"

    def test_route_to_planner(self) -> None:
        """selected_tool_group=pytc_mito → planner。"""
        state = {"selected_tool_group": "pytc_mito"}
        assert route_after_routing(state) == "planner"

    def test_route_to_end_when_missing(self) -> None:
        """selected_tool_group 不存在 → __end__。"""
        state = {}
        assert route_after_routing(state) == "__end__"
