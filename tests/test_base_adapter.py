"""ToolAdapter 基类 required_format 属性测试。"""

from __future__ import annotations

from em_recon_agent.tools.base import ToolAdapter, ToolResult


class _MockAdapter(ToolAdapter):
    """最小 mock 子类，用于测试基类默认行为。"""

    @property
    def name(self) -> str:
        return "mock"

    def check_env(self) -> bool:
        return True

    def run(self, args: dict) -> ToolResult:  # type: ignore[override]
        return ToolResult(exit_code=0)


class TestRequiredFormat:
    """测试 required_format 属性。"""

    def test_base_adapter_required_format_default(self) -> None:
        """基类默认 required_format 为 'any'。"""
        adapter = _MockAdapter(repo_path="/fake")
        assert adapter.required_format == "any"
