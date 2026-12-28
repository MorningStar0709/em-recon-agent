"""测试 Human-in-the-loop 节点。"""

from __future__ import annotations

from unittest.mock import patch

from em_recon_agent.nodes.human_review import human_review_node, route_after_human_review
from em_recon_agent.state import AgentState


def _make_state(**overrides) -> AgentState:
    """构建最小化 AgentState。"""
    base: AgentState = {
        "user_query": "test",
        "data_path": "/data/test",
        "messages": [],
    }
    base.update(overrides)
    return base


class TestHumanReviewNode:
    """human_review_node 基本行为（mock interrupt）。"""

    @patch("em_recon_agent.nodes.human_review.interrupt")
    def test_returns_user_decision_accept(self, mock_interrupt) -> None:
        mock_interrupt.return_value = "accept"
        state = _make_state(eval_result={"metrics": {"dice": 0.9}, "summary": "Good"})
        result = human_review_node(state)
        assert result["user_decision"] == "accept"

    @patch("em_recon_agent.nodes.human_review.interrupt")
    def test_returns_user_decision_fine_tune(self, mock_interrupt) -> None:
        mock_interrupt.return_value = "fine_tune"
        state = _make_state(eval_result={"metrics": {}, "summary": "Needs improvement"})
        result = human_review_node(state)
        assert result["user_decision"] == "fine_tune"

    @patch("em_recon_agent.nodes.human_review.interrupt")
    def test_returns_user_decision_abort(self, mock_interrupt) -> None:
        mock_interrupt.return_value = "abort"
        state = _make_state(eval_result={})
        result = human_review_node(state)
        assert result["user_decision"] == "abort"

    @patch("em_recon_agent.nodes.human_review.interrupt")
    def test_interrupt_receives_eval_info(self, mock_interrupt) -> None:
        mock_interrupt.return_value = "accept"
        state = _make_state(eval_result={"metrics": {"dice": 0.85}, "summary": "Test summary"})
        human_review_node(state)

        # 验证 interrupt 被调用时传入了正确信息
        call_args = mock_interrupt.call_args[0][0]
        assert call_args["type"] == "quality_review"
        assert call_args["metrics"]["dice"] == 0.85
        assert call_args["summary"] == "Test summary"
        assert "accept" in call_args["options"]
        assert "fine_tune" in call_args["options"]
        assert "abort" in call_args["options"]


class TestRouteAfterHumanReview:
    """route_after_human_review 条件路由。"""

    def test_accept_routes_to_presenter(self) -> None:
        state = _make_state(user_decision="accept")
        assert route_after_human_review(state) == "presenter"

    def test_fine_tune_routes_to_trainer(self) -> None:
        state = _make_state(user_decision="fine_tune")
        assert route_after_human_review(state) == "trainer"

    def test_abort_routes_to_presenter(self) -> None:
        state = _make_state(user_decision="abort")
        assert route_after_human_review(state) == "presenter"

    def test_default_routes_to_presenter(self) -> None:
        state = _make_state()
        assert route_after_human_review(state) == "presenter"
