"""测试 ToolAdapter 新增 evaluate()/fine_tune() 默认实现不破坏现有 adapter。"""

from __future__ import annotations

from typing import Any

import pytest

from em_recon_agent.tools.base import EvalResult, ToolAdapter, ToolResult


class _DummyAdapter(ToolAdapter):
    """最小化 adapter 用于测试基类默认实现。"""

    @property
    def name(self) -> str:
        return "dummy"

    def check_env(self) -> bool:
        return True

    def run(self, args: dict[str, Any]) -> ToolResult:
        return ToolResult(exit_code=0, outputs={"output_files": ["test.h5"]})


@pytest.fixture()
def adapter() -> _DummyAdapter:
    return _DummyAdapter(repo_path="/tmp/dummy")


class TestEvalResultDefaults:
    """EvalResult 数据类默认值。"""

    def test_default_values(self) -> None:
        r = EvalResult()
        assert r.metrics == {}
        assert r.needs_review is False
        assert r.summary == ""
        assert r.gt_available is False

    def test_custom_values(self) -> None:
        r = EvalResult(metrics={"dice": 0.85}, needs_review=True, summary="Good", gt_available=True)
        assert r.metrics["dice"] == 0.85
        assert r.needs_review is True


class TestEvaluateDefault:
    """基类 evaluate() 默认实现。"""

    def test_returns_eval_result(self, adapter: _DummyAdapter) -> None:
        result = adapter.evaluate({"output_files": ["pred.h5"]})
        assert isinstance(result, EvalResult)

    def test_needs_review_false_by_default(self, adapter: _DummyAdapter) -> None:
        result = adapter.evaluate({})
        assert result.needs_review is False

    def test_summary_indicates_not_implemented(self, adapter: _DummyAdapter) -> None:
        result = adapter.evaluate({})
        assert "No evaluation implemented" in result.summary

    def test_accepts_gt_path(self, adapter: _DummyAdapter) -> None:
        result = adapter.evaluate({}, gt_path="/data/gt.h5")
        assert isinstance(result, EvalResult)


class TestFineTuneDefault:
    """基类 fine_tune() 默认实现。"""

    def test_returns_tool_result(self, adapter: _DummyAdapter) -> None:
        result = adapter.fine_tune({"data_path": "/data"})
        assert isinstance(result, ToolResult)

    def test_not_supported_exit_code(self, adapter: _DummyAdapter) -> None:
        result = adapter.fine_tune({})
        assert result.exit_code == 1
        assert result.error_code == "CRASH"
        assert result.retryable is False

    def test_stderr_contains_adapter_name(self, adapter: _DummyAdapter) -> None:
        result = adapter.fine_tune({})
        assert "dummy" in result.stderr

    def test_supports_fine_tune_false(self, adapter: _DummyAdapter) -> None:
        assert adapter.supports_fine_tune is False


class TestExistingAdaptersUnbroken:
    """验证现有 adapter 无需修改即可继承新接口。"""

    def test_mitonet_inherits_evaluate(self) -> None:
        from em_recon_agent.tools.mitonet_adapter import MitoNetAdapter

        adapter = MitoNetAdapter(repo_path="/tmp")
        result = adapter.evaluate({})
        assert isinstance(result, EvalResult)
        # 默认自动通过，避免阻塞流程
        assert result.needs_review is False

    def test_mitonet_supports_fine_tune(self) -> None:
        from em_recon_agent.tools.mitonet_adapter import MitoNetAdapter

        adapter = MitoNetAdapter(repo_path="/tmp")
        # MitoNet 支持微调
        assert adapter.supports_fine_tune is True
