"""测试 Trainer 节点。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from em_recon_agent.nodes.trainer import route_after_trainer, trainer_node
from em_recon_agent.nodes.training_monitor import MonitorVerdict
from em_recon_agent.nodes.training_review import training_review_node
from em_recon_agent.scripts.training_metrics_protocol import TrainingStatus, write_status
from em_recon_agent.state import AgentState
from em_recon_agent.tools.base import ToolResult


def _make_state(**overrides) -> AgentState:
    """构建最小化 AgentState。"""
    base: AgentState = {
        "user_query": "test",
        "data_path": "/data/test",
        "messages": [],
    }
    base.update(overrides)
    return base


class TestTrainerNode:
    """trainer_node 基本行为。"""

    def test_no_tool_group_returns_error(self) -> None:
        state = _make_state(selected_tool_group="none")
        result = trainer_node(state)
        steps = result["execution_steps"]
        assert len(steps) == 1
        assert steps[0].exit_code == 1
        assert steps[0].error_code == "CRASH"

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_adapter_not_support_finetune(self, mock_get_adapter) -> None:
        mock_adapter = MagicMock()
        mock_adapter.name = "test_adapter"
        mock_adapter.supports_fine_tune = False
        mock_get_adapter.return_value = mock_adapter

        state = _make_state(selected_tool_group="test_group")
        result = trainer_node(state)
        steps = result["execution_steps"]
        assert steps[0].exit_code == 1
        assert "not supported" in steps[0].stderr

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_dry_run_skips_training(self, mock_get_adapter) -> None:
        mock_adapter = MagicMock()
        mock_adapter.name = "mitonet"
        mock_adapter.supports_fine_tune = True
        mock_get_adapter.return_value = mock_adapter

        state = _make_state(selected_tool_group="mitonet_mito", dry_run=True)
        result = trainer_node(state)
        steps = result["execution_steps"]
        assert steps[0].exit_code == 0
        assert "dry-run" in steps[0].stdout

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_successful_finetune_updates_checkpoint(self, mock_get_adapter) -> None:
        mock_adapter = MagicMock()
        mock_adapter.name = "mitonet"
        mock_adapter.supports_fine_tune = True
        mock_adapter.fine_tune.return_value = ToolResult(
            exit_code=0,
            stdout="Training complete",
            outputs={"checkpoint": "/new/checkpoint.pth"},
        )
        mock_get_adapter.return_value = mock_adapter

        state = _make_state(selected_tool_group="mitonet_mito")
        result = trainer_node(state)

        mock_adapter.fine_tune.assert_called_once()
        assert result["checkpoint"] == "/new/checkpoint.pth"
        assert result["execution_steps"][0].exit_code == 0

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_failed_finetune_no_checkpoint(self, mock_get_adapter) -> None:
        mock_adapter = MagicMock()
        mock_adapter.name = "mitonet"
        mock_adapter.supports_fine_tune = True
        mock_adapter.fine_tune.return_value = ToolResult(
            exit_code=1,
            stderr="CUDA out of memory",
            error_code="OOM",
            retryable=True,
        )
        mock_get_adapter.return_value = mock_adapter

        state = _make_state(selected_tool_group="mitonet_mito")
        result = trainer_node(state)

        assert "checkpoint" not in result
        assert result["execution_steps"][0].exit_code == 1
        assert result["execution_steps"][0].error_code == "OOM"

    def test_unknown_adapter_returns_error(self) -> None:
        state = _make_state(selected_tool_group="unknown_group")
        result = trainer_node(state)
        steps = result["execution_steps"]
        assert steps[0].exit_code == 1


class TestTrainerWithMonitor:
    """训练监测循环集成。"""

    def _mock_adapter(
        self, mock_get_adapter: MagicMock, proc: MagicMock | None = None
    ) -> MagicMock:
        mock_adapter = MagicMock()
        mock_adapter.name = "mitonet"
        mock_adapter.supports_fine_tune = True
        mock_adapter.fine_tune_async.return_value = proc
        mock_get_adapter.return_value = mock_adapter
        return mock_adapter

    def _mock_proc(self, exit_code: int = 0, polls: tuple = (None, 0)) -> MagicMock:
        proc = MagicMock()
        proc.poll.side_effect = list(polls)
        proc.wait.return_value = exit_code
        proc.pid = 12345
        proc.stdout = None
        proc.stderr = None
        return proc

    @patch("em_recon_agent.nodes.trainer.time.sleep")
    @patch("em_recon_agent.nodes.trainer.TrainingMonitor")
    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_trainer_with_monitor_normal(
        self,
        mock_get_adapter: MagicMock,
        mock_monitor_cls: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        proc = self._mock_proc()
        mock_adapter = self._mock_adapter(mock_get_adapter, proc)
        mock_monitor_cls.return_value.check.return_value = None

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
        )
        result = trainer_node(state)

        mock_adapter.fine_tune_async.assert_called_once()
        mock_adapter.fine_tune.assert_not_called()
        assert result["execution_steps"][0].exit_code == 0
        assert result["training_alert"] is None

    @patch("em_recon_agent.nodes.trainer.time.sleep")
    @patch("em_recon_agent.nodes.trainer.TrainingMonitor")
    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_trainer_alert_returns_interrupt_signal(
        self,
        mock_get_adapter: MagicMock,
        mock_monitor_cls: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        proc = self._mock_proc(polls=(None,))
        self._mock_adapter(mock_get_adapter, proc)
        mock_monitor_cls.return_value.check.return_value = MonitorVerdict(
            needs_attention=True,
            severity="warning",
            reasoning="loss 震荡",
            suggested_action="pause",
            confidence=0.8,
            progress_pct=0.3,
        )

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
        )
        result = trainer_node(state)

        alert = result["training_alert"]
        assert alert["awaiting_decision"] is True
        assert alert["reasoning"] == "loss 震荡"
        assert (tmp_path / "pause.flag").is_file()
        assert "execution_steps" not in result  # 训练未完成，不记录步骤

    @patch("em_recon_agent.nodes.trainer.time.sleep")
    @patch("em_recon_agent.nodes.trainer.TrainingMonitor")
    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_auto_stop_on_critical_verdict(
        self,
        mock_get_adapter: MagicMock,
        mock_monitor_cls: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        proc = self._mock_proc()
        self._mock_adapter(mock_get_adapter, proc)
        mock_monitor_cls.return_value.check.return_value = MonitorVerdict(
            needs_attention=True,
            severity="critical",
            reasoning="loss NaN",
            suggested_action="stop",
            confidence=0.99,
            progress_pct=0.3,
        )

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            auto_stop_threshold=0.9,
            training_control_dir=str(tmp_path),
        )
        result = trainer_node(state)

        assert (tmp_path / "stop.flag").is_file()
        alert = result["training_alert"]
        assert alert["stopped"] is True
        assert alert["awaiting_decision"] is False
        assert alert["stop_reason"] == "auto_stop"
        assert result["execution_steps"][0].outputs["training_stopped"] is True

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_sync_fallback_when_async_unsupported(
        self, mock_get_adapter: MagicMock, tmp_path: Path
    ) -> None:
        mock_adapter = self._mock_adapter(mock_get_adapter, proc=None)
        mock_adapter.fine_tune.return_value = ToolResult(
            exit_code=0, outputs={"checkpoint": "/ckpt.pth"}
        )

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
        )
        result = trainer_node(state)

        mock_adapter.fine_tune.assert_called_once()
        assert result["checkpoint"] == "/ckpt.pth"

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_silent_mode_uses_sync(self, mock_get_adapter: MagicMock, tmp_path: Path) -> None:
        mock_adapter = self._mock_adapter(mock_get_adapter)
        mock_adapter.fine_tune.return_value = ToolResult(
            exit_code=0, outputs={"checkpoint": "/ckpt.pth"}
        )

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="silent",
            training_control_dir=str(tmp_path),
        )
        result = trainer_node(state)

        mock_adapter.fine_tune.assert_called_once()
        mock_adapter.fine_tune_async.assert_not_called()
        assert result["execution_steps"][0].exit_code == 0

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_user_stop_sends_stop_flag(self, mock_get_adapter: MagicMock, tmp_path: Path) -> None:
        mock_adapter = self._mock_adapter(mock_get_adapter)
        # 子进程已响应 stop（终态）→ _wait_for_stop 立即返回成功
        write_status(
            tmp_path,
            TrainingStatus(
                state="STOPPED", epoch=5, total_epochs=50, checkpoint_path="/ckpt_epoch5.pth"
            ),
        )

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
            training_decision="stop",
            training_alert={"awaiting_decision": True, "reasoning": "loss 发散"},
        )
        result = trainer_node(state)

        mock_adapter.fine_tune_async.assert_not_called()
        mock_adapter.fine_tune.assert_not_called()
        assert (tmp_path / "stop.flag").is_file()
        assert result["training_decision"] is None
        assert result["training_alert"]["stopped"] is True
        step = result["execution_steps"][0]
        assert step.outputs["training_stopped"] is True
        assert step.outputs["checkpoint"] == "/ckpt_epoch5.pth"

    @patch("em_recon_agent.nodes.trainer._STOP_WAIT_SECONDS", 0)
    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_user_stop_timeout_reports_timeout(
        self, mock_get_adapter: MagicMock, tmp_path: Path
    ) -> None:
        """子进程未在超时窗口内停止 → 如实上报 TIMEOUT（不假报成功）。"""
        self._mock_adapter(mock_get_adapter)
        # status 保持 TRAINING（子进程未响应 stop.flag）
        write_status(tmp_path, TrainingStatus(state="TRAINING", epoch=5, total_epochs=50))

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
            training_decision="stop",
            training_alert={"awaiting_decision": True, "reasoning": "loss 发散"},
        )
        result = trainer_node(state)

        step = result["execution_steps"][0]
        assert step.exit_code == 1
        assert step.error_code == "TIMEOUT"
        assert step.outputs["training_stopped"] is False
        assert result["training_alert"]["stopped"] is False

    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_async_start_failure_falls_back_to_sync(
        self, mock_get_adapter: MagicMock, tmp_path: Path
    ) -> None:
        """fine_tune_async 抛 OSError（启动失败）→ 回退同步 fine_tune（不崩溃）。"""
        mock_adapter = self._mock_adapter(mock_get_adapter)
        mock_adapter.fine_tune_async.side_effect = OSError("conda env not found")
        mock_adapter.fine_tune.return_value = ToolResult(
            exit_code=0, outputs={"checkpoint": "/ckpt.pth"}
        )

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
        )
        result = trainer_node(state)

        mock_adapter.fine_tune.assert_called_once()
        assert result["checkpoint"] == "/ckpt.pth"

    @patch("em_recon_agent.nodes.trainer.time.sleep")
    @patch("em_recon_agent.nodes.trainer.TrainingMonitor")
    @patch("em_recon_agent.nodes.trainer.get_adapter")
    def test_user_continue_reattaches(
        self,
        mock_get_adapter: MagicMock,
        mock_monitor_cls: MagicMock,
        mock_sleep: MagicMock,
        tmp_path: Path,
    ) -> None:
        mock_adapter = self._mock_adapter(mock_get_adapter)
        write_status(tmp_path, TrainingStatus(state="PAUSED", epoch=5, total_epochs=50))
        (tmp_path / "pause.flag").touch()

        def _finish_training() -> None:
            write_status(
                tmp_path,
                TrainingStatus(
                    state="COMPLETED", epoch=50, total_epochs=50, checkpoint_path="/ckpt_final.pth"
                ),
            )
            return None

        mock_monitor_cls.return_value.check.side_effect = _finish_training

        state = _make_state(
            selected_tool_group="mitonet_mito",
            monitor_mode="smart",
            training_control_dir=str(tmp_path),
            training_decision="continue",
        )
        result = trainer_node(state)

        mock_adapter.fine_tune_async.assert_not_called()  # 重接管，不重启训练
        assert not (tmp_path / "pause.flag").exists()  # send_resume 生效
        assert result["training_decision"] is None
        assert result["checkpoint"] == "/ckpt_final.pth"
        assert result["execution_steps"][0].exit_code == 0


class TestRouteAfterTrainer:
    """route_after_trainer 条件路由。"""

    def test_alert_awaiting_routes_to_review(self) -> None:
        state = _make_state(training_alert={"awaiting_decision": True})
        assert route_after_trainer(state) == "training_review"

    def test_alert_stopped_routes_to_presenter(self) -> None:
        state = _make_state(training_alert={"stopped": True, "awaiting_decision": False})
        assert route_after_trainer(state) == "presenter"

    def test_no_alert_routes_to_executor(self) -> None:
        assert route_after_trainer(_make_state()) == "executor"

    def test_alert_none_routes_to_executor(self) -> None:
        assert route_after_trainer(_make_state(training_alert=None)) == "executor"


class TestTrainingReviewNode:
    """training_review 纯 interrupt 节点。"""

    @patch("em_recon_agent.nodes.training_review.interrupt")
    def test_returns_user_decision(self, mock_interrupt: MagicMock) -> None:
        mock_interrupt.return_value = "stop"
        state = _make_state(training_alert={"awaiting_decision": True, "reasoning": "loss 发散"})

        result = training_review_node(state)

        assert result["training_decision"] == "stop"
        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "training_alert"
        assert payload["options"] == ["continue", "stop"]
