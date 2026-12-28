"""测试 Evaluator 节点。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from em_recon_agent.nodes.evaluator import evaluator_node, route_after_evaluation
from em_recon_agent.state import AgentState, StepResult


def _make_state(**overrides) -> AgentState:
    """构建最小化 AgentState。"""
    base: AgentState = {
        "user_query": "test",
        "data_path": "/data/test",
        "messages": [],
    }
    base.update(overrides)
    return base


class TestEvaluatorNode:
    """evaluator_node 基本行为。"""

    def test_no_tool_group_skips(self) -> None:
        state = _make_state(selected_tool_group="none")
        result = evaluator_node(state)
        assert result["eval_result"]["needs_review"] is False

    def test_no_execution_steps_skips(self) -> None:
        state = _make_state(selected_tool_group="mitonet_mito", execution_steps=[])
        result = evaluator_node(state)
        assert result["eval_result"]["needs_review"] is False

    def test_dry_run_skips_evaluation(self) -> None:
        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "/out"})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            dry_run=True,
        )
        result = evaluator_node(state)
        assert result["eval_result"]["needs_review"] is False
        assert "dry-run" in result["eval_result"]["summary"]

    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_calls_adapter_evaluate(self, mock_get_adapter) -> None:
        from em_recon_agent.tools.base import EvalResult

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(
            metrics={"dice": 0.9}, needs_review=False, summary="Good quality"
        )

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": "/out"})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
        )
        result = evaluator_node(state)

        mock_adapter.evaluate.assert_called_once()
        assert result["eval_result"]["metrics"]["dice"] == 0.9
        assert result["eval_result"]["needs_review"] is False

    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_adapter_error_returns_needs_review(self, mock_get_adapter) -> None:
        mock_get_adapter.side_effect = ValueError("Unknown adapter")

        step = StepResult(tool="x", exit_code=0, outputs={})
        state = _make_state(selected_tool_group="bad_group", execution_steps=[step])
        result = evaluator_node(state)
        assert result["eval_result"]["needs_review"] is True


class TestRouteAfterEvaluation:
    """route_after_evaluation 条件路由。"""

    def test_auto_pass_when_no_review(self) -> None:
        state = _make_state(eval_result={"needs_review": False})
        assert route_after_evaluation(state) == "presenter"

    def test_human_review_when_needed(self) -> None:
        state = _make_state(eval_result={"needs_review": True})
        assert route_after_evaluation(state) == "human_review"

    def test_default_no_eval_result(self) -> None:
        state = _make_state()
        assert route_after_evaluation(state) == "presenter"


def _write_h5(path: Path) -> None:
    data = np.zeros((8, 8, 8), dtype=np.float32)
    data[2:6, 2:6, 2:6] = 0.9
    with h5py.File(str(path), "w") as f:
        f.create_dataset("main", data=data)


def _audit_payload(
    verdict: str,
    confidence: object,
    llm_available: bool = True,
    topology_anomaly: bool = False,
    low_confidence_ratio: float = 0.01,
) -> dict:
    return {
        "programmatic": {
            "connectivity": {"count": 1},
            "topology": {"mean_genus": 0.0, "topology_anomaly": topology_anomaly},
            "uncertainty": {"low_confidence_ratio": low_confidence_ratio},
        },
        "llm_decision": {
            "verdict": verdict,
            "confidence": confidence,
            "reasoning": "测试理由",
            "flags": [],
            "llm_available": llm_available,
        },
    }


class TestLLMAuditNoGT:
    """GT 不可用时走结构审计 + LLM 综合判断。"""

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_llm_audit_no_gt(self, mock_get_adapter, mock_audit, tmp_path: Path) -> None:
        from em_recon_agent.tools.base import EvalResult

        pred = tmp_path / "pred.h5"
        _write_h5(pred)

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(
            metrics={}, needs_review=False, summary="No GT", gt_available=False
        )
        mock_audit.return_value = _audit_payload("questionable", 0.6)

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(pred)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)

        mock_audit.assert_called_once()
        eval_result = result["eval_result"]
        assert eval_result["needs_review"] is True
        assert "questionable" in eval_result["summary"]
        assert eval_result["structure_audit"]["llm_decision"]["verdict"] == "questionable"
        assert eval_result["metrics"]["mito_count"] == 1

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_llm_audit_usable_auto_pass(self, mock_get_adapter, mock_audit, tmp_path: Path) -> None:
        from em_recon_agent.tools.base import EvalResult

        pred = tmp_path / "pred.h5"
        _write_h5(pred)

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)
        mock_audit.return_value = _audit_payload("usable", 0.95)

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(pred)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)

        assert result["eval_result"]["needs_review"] is False

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_llm_unavailable_programmatic_ok_auto_pass(
        self, mock_get_adapter, mock_audit, tmp_path: Path
    ) -> None:
        """LLM 不可用且程序化指标正常 → 自动通过（不强制阻断人工复核）。"""
        from em_recon_agent.tools.base import EvalResult

        pred = tmp_path / "pred.h5"
        _write_h5(pred)

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)
        mock_audit.return_value = _audit_payload("unknown", 0.0, llm_available=False)

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(pred)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)

        eval_result = result["eval_result"]
        assert eval_result["needs_review"] is False
        # 程序化指标仍保留
        assert eval_result["metrics"]["mito_count"] == 1

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_llm_unavailable_programmatic_anomaly_reviews(
        self, mock_get_adapter, mock_audit, tmp_path: Path
    ) -> None:
        """LLM 不可用但程序化指标异常 → 升级为人工复核。"""
        from em_recon_agent.tools.base import EvalResult

        pred = tmp_path / "pred.h5"
        _write_h5(pred)

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)
        mock_audit.return_value = _audit_payload(
            "unknown", 0.0, llm_available=False, topology_anomaly=True
        )

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(pred)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)
        assert result["eval_result"]["needs_review"] is True

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_llm_dirty_confidence_no_crash(
        self, mock_get_adapter, mock_audit, tmp_path: Path
    ) -> None:
        """LLM 返回非数值 confidence（如 "high"）→ coercion 防御，不崩溃。"""
        from em_recon_agent.tools.base import EvalResult

        pred = tmp_path / "pred.h5"
        _write_h5(pred)

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)
        # verdict=usable 但 confidence 是字符串 → coerce 为 0.0 → 不满足 ≥0.7 → 升级
        mock_audit.return_value = _audit_payload("usable", "high")

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(pred)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)
        assert result["eval_result"]["needs_review"] is True

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_output_directory_fallback_finds_pred_h5(
        self, mock_get_adapter, mock_audit, tmp_path: Path
    ) -> None:
        """adapter 输出契约为目录时，回退搜索 *_pred.h5（生产契约闭环）。"""
        from em_recon_agent.tools.base import EvalResult

        out_dir = tmp_path / "mitonet_pred"
        out_dir.mkdir()
        _write_h5(out_dir / "test_im_pred.h5")

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)
        mock_audit.return_value = _audit_payload("usable", 0.95)

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(out_dir)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)

        # 目录回退必须触发审计（此前契约不匹配导致审计静默缺失）
        mock_audit.assert_called_once()
        assert result["eval_result"]["needs_review"] is False

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_no_pred_found_skips_audit(self, mock_get_adapter, mock_audit, tmp_path: Path) -> None:
        """outputs 中无 HDF5（文件或目录）→ 跳过审计不崩溃。"""
        from em_recon_agent.tools.base import EvalResult

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)

        step = StepResult(tool="x", exit_code=0, outputs={"output_path": str(tmp_path)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)
        mock_audit.assert_not_called()
        assert result["eval_result"]["needs_review"] is False

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_nnunet_nifti_no_gt_flags_review(
        self, mock_get_adapter, mock_audit, tmp_path: Path
    ) -> None:
        """nnUNet 风格：输出 NIfTI（非 HDF5）+ 无 GT + 有真实预测 → needs_review=True。

        真实无 GT 场景的微调触发入口：系统无法自动审计时交人工决策。
        """
        from em_recon_agent.tools.base import EvalResult

        pred_dir = tmp_path / "predictions_ts"
        pred_dir.mkdir()
        (pred_dir / "pred.nii.gz").write_bytes(b"\x00")

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(metrics={}, needs_review=False)

        step = StepResult(tool="nnunet", exit_code=0, outputs={"output_folder": str(pred_dir)})
        state = _make_state(
            selected_tool_group="nnunet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)
        mock_audit.assert_not_called()
        assert result["eval_result"]["needs_review"] is True
        assert "人工决策" in result["eval_result"]["summary"]

    @patch("em_recon_agent.nodes.evaluator.audit_prediction")
    @patch("em_recon_agent.nodes.evaluator.get_adapter")
    def test_gt_present_skips_llm_audit(self, mock_get_adapter, mock_audit, tmp_path: Path) -> None:
        from em_recon_agent.tools.base import EvalResult

        pred = tmp_path / "pred.h5"
        _write_h5(pred)
        gt_dir = tmp_path / "Mito"
        gt_dir.mkdir()

        mock_adapter = mock_get_adapter.return_value
        mock_adapter.evaluate.return_value = EvalResult(
            metrics={"dice": 0.9}, needs_review=False, gt_available=True
        )

        step = StepResult(tool="mitonet", exit_code=0, outputs={"output_path": str(pred)})
        state = _make_state(
            selected_tool_group="mitonet_mito",
            execution_steps=[step],
            data_path=str(tmp_path / "em"),
        )
        result = evaluator_node(state)

        mock_audit.assert_not_called()
        assert result["eval_result"]["metrics"]["dice"] == 0.9
