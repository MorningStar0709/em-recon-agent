"""训练监测模块测试：metrics 协议、文件信号控制通道、监测协程。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from em_recon_agent.nodes.training_monitor import TrainingMonitor
from em_recon_agent.scripts.training_control import TrainingController
from em_recon_agent.scripts.training_metrics_protocol import (
    EpochMetric,
    TrainingStatus,
    append_metric,
    read_metrics,
    read_status,
    write_status,
)


class TestMetricsProtocol:
    """metrics.jsonl / status.json 读写协议。"""

    def test_metrics_protocol(self, tmp_path: Path) -> None:
        append_metric(
            tmp_path,
            EpochMetric(epoch=1, train_loss=0.5, val_loss=0.6, lr=1e-3, elapsed_seconds=10.0),
        )
        append_metric(tmp_path, EpochMetric(epoch=2, train_loss=0.4))

        metrics = read_metrics(tmp_path)

        assert len(metrics) == 2
        assert metrics[0].epoch == 1
        assert metrics[0].train_loss == 0.5
        assert metrics[0].val_loss == 0.6
        assert metrics[0].lr == 1e-3
        assert metrics[1].val_loss is None
        assert metrics[1].lr == 0.0

    def test_read_metrics_empty_dir(self, tmp_path: Path) -> None:
        assert read_metrics(tmp_path) == []

    def test_read_metrics_tolerates_partial_last_line(self, tmp_path: Path) -> None:
        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))
        # 模拟训练进程崩溃导致的半写行
        with open(tmp_path / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write('{"epoch": 2, "train_los')

        metrics = read_metrics(tmp_path)
        assert len(metrics) == 1
        assert metrics[0].epoch == 1

    def test_status_roundtrip(self, tmp_path: Path) -> None:
        write_status(
            tmp_path,
            TrainingStatus(state="TRAINING", epoch=3, total_epochs=50, checkpoint_path="/ckpt.pth"),
        )
        status = read_status(tmp_path)
        assert status is not None
        assert status.state == "TRAINING"
        assert status.epoch == 3
        assert status.total_epochs == 50
        assert status.checkpoint_path == "/ckpt.pth"
        assert status.timestamp  # 自动填充

    def test_write_status_atomic_no_tmp_residue(self, tmp_path: Path) -> None:
        write_status(tmp_path, TrainingStatus(state="TRAINING", epoch=1, total_epochs=10))
        names = [p.name for p in tmp_path.iterdir()]
        assert "status.json" in names
        assert not any(name.endswith(".tmp") for name in names)

    def test_read_status_missing(self, tmp_path: Path) -> None:
        assert read_status(tmp_path) is None

    def test_read_status_tolerates_corrupt_json(self, tmp_path: Path) -> None:
        (tmp_path / "status.json").write_text("{corrupt", encoding="utf-8")
        assert read_status(tmp_path) is None


class TestControlChannel:
    """文件信号控制通道。"""

    def test_control_channel(self, tmp_path: Path) -> None:
        controller = TrainingController(tmp_path)
        controller.send_pause()
        assert (tmp_path / "pause.flag").is_file()
        controller.send_resume()
        assert not (tmp_path / "pause.flag").exists()
        controller.send_stop()
        assert (tmp_path / "stop.flag").is_file()

    def test_resume_idempotent_without_flag(self, tmp_path: Path) -> None:
        controller = TrainingController(tmp_path)
        controller.send_resume()  # pause.flag 不存在也不报错
        assert not (tmp_path / "pause.flag").exists()

    def test_send_stop_clears_pause_flag(self, tmp_path: Path) -> None:
        """stop 语义优先：send_stop 同时清除 pause.flag。

        否则 is_alive() 对暂停中的训练恒返回存活，停止等待循环会无谓打满超时。
        """
        controller = TrainingController(tmp_path)
        controller.send_pause()
        assert (tmp_path / "pause.flag").is_file()

        controller.send_stop()

        assert (tmp_path / "stop.flag").is_file()
        assert not (tmp_path / "pause.flag").exists()

    def test_read_status_via_controller(self, tmp_path: Path) -> None:
        write_status(tmp_path, TrainingStatus(state="TRAINING", epoch=5, total_epochs=50))
        status = TrainingController(tmp_path).read_status()
        assert status is not None
        assert status.epoch == 5

    def test_is_alive_fresh_status(self, tmp_path: Path) -> None:
        write_status(tmp_path, TrainingStatus(state="TRAINING", epoch=1, total_epochs=10))
        assert TrainingController(tmp_path).is_alive(timeout_seconds=60) is True

    def test_is_alive_stale_status(self, tmp_path: Path) -> None:
        write_status(tmp_path, TrainingStatus(state="TRAINING", epoch=1, total_epochs=10))
        old = time.time() - 3600
        os.utime(tmp_path / "status.json", (old, old))
        assert TrainingController(tmp_path).is_alive(timeout_seconds=60) is False

    def test_is_alive_no_status(self, tmp_path: Path) -> None:
        assert TrainingController(tmp_path).is_alive() is False

    def test_is_alive_terminal_state(self, tmp_path: Path) -> None:
        write_status(tmp_path, TrainingStatus(state="COMPLETED", epoch=50, total_epochs=50))
        assert TrainingController(tmp_path).is_alive() is False


def _make_llm(verdict: dict) -> MagicMock:
    model = MagicMock()
    response = MagicMock()
    response.content = json.dumps(verdict)
    model.invoke.return_value = response
    return model


_NORMAL_LLM_VERDICT = {
    "needs_attention": False,
    "severity": "info",
    "reasoning": "loss 正常下降",
    "suggested_action": "continue",
    "confidence": 0.9,
}


class TestMonitorTrigger:
    """百分比触发 + 异常趋势检测。"""

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_monitor_trigger_at_10_percent(
        self, mock_llm_factory: MagicMock, tmp_path: Path
    ) -> None:
        mock_llm_factory.return_value = _make_llm(_NORMAL_LLM_VERDICT)
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)

        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))
        verdict = monitor.check()

        assert verdict is not None
        assert verdict.needs_attention is False
        assert verdict.progress_pct == pytest.approx(0.1)
        assert verdict.suggested_action == "continue"

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_no_trigger_below_threshold(self, mock_llm_factory: MagicMock, tmp_path: Path) -> None:
        mock_llm_factory.return_value = _make_llm(_NORMAL_LLM_VERDICT)
        monitor = TrainingMonitor(tmp_path, total_epochs=100, monitor_pct=0.10)

        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))  # 1% < 10%
        assert monitor.check() is None

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_no_duplicate_trigger_at_same_progress(
        self, mock_llm_factory: MagicMock, tmp_path: Path
    ) -> None:
        mock_llm_factory.return_value = _make_llm(_NORMAL_LLM_VERDICT)
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)

        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))
        assert monitor.check() is not None  # 10% 首次触发
        assert monitor.check() is None  # 进度未推进 + 时间未兜底 → 不重复触发

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_anomaly_detection(self, mock_llm_factory: MagicMock, tmp_path: Path) -> None:
        mock_llm_factory.return_value = _make_llm(
            {
                "needs_attention": True,
                "severity": "critical",
                "reasoning": "loss 连续上升，疑似发散",
                "suggested_action": "stop",
                "confidence": 0.95,
            }
        )
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)

        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=9.9))
        verdict = monitor.check()

        assert verdict is not None
        assert verdict.needs_attention is True
        assert verdict.severity == "critical"
        assert verdict.suggested_action == "stop"
        assert verdict.confidence == pytest.approx(0.95)

    def test_silent_mode_never_triggers(self, tmp_path: Path) -> None:
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10, mode="silent")
        append_metric(tmp_path, EpochMetric(epoch=5, train_loss=0.5))
        assert monitor.check() is None

    def test_nan_loss_shortcut(self, tmp_path: Path) -> None:
        # NaN loss → 程序化预检直接 critical，不依赖 LLM
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)
        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=float("nan")))

        verdict = monitor.check()

        assert verdict is not None
        assert verdict.needs_attention is True
        assert verdict.severity == "critical"
        assert verdict.suggested_action == "stop"

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_time_fallback_trigger(self, mock_llm_factory: MagicMock, tmp_path: Path) -> None:
        mock_llm_factory.return_value = _make_llm(_NORMAL_LLM_VERDICT)
        monitor = TrainingMonitor(tmp_path, total_epochs=100, monitor_pct=0.50)
        monitor._last_trigger_time = time.time() - 1000  # 超过 900s 兜底

        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))  # 1% << 50%
        verdict = monitor.check()

        assert verdict is not None

    def test_llm_unavailable_returns_info_verdict(self, tmp_path: Path) -> None:
        with patch("em_recon_agent.nodes.training_monitor.create_chat_model", return_value=None):
            monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)
            append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))

            verdict = monitor.check()

            assert verdict is not None
            assert verdict.needs_attention is False
            assert verdict.severity == "info"


class TestMonitorValidation:
    """monitor_pct 范围校验（0/负数会导致每轮询一次 LLM 调用）。"""

    @pytest.mark.parametrize("bad_pct", [0.0, -0.1, 1.5])
    def test_invalid_monitor_pct_raises(self, bad_pct: float, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="monitor_pct"):
            TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=bad_pct)


class TestMonitorCoercion:
    """LLM 脏数据字段级类型收敛。"""

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_string_bool_false_not_misjudged(
        self, mock_llm_factory: MagicMock, tmp_path: Path
    ) -> None:
        """LLM 返回字符串 "false"：bool("false") 恒 True 的误判必须被 coercion 拦截。"""
        mock_llm_factory.return_value = _make_llm(
            {
                "needs_attention": "false",  # 字符串，非布尔
                "severity": "info",
                "reasoning": "训练健康",
                "suggested_action": "continue",
                "confidence": 0.9,
            }
        )
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)
        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))

        verdict = monitor.check()

        assert verdict is not None
        assert verdict.needs_attention is False

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_non_numeric_confidence_coerced(
        self, mock_llm_factory: MagicMock, tmp_path: Path
    ) -> None:
        """LLM 返回非数值 confidence → 安全转换为 0.0，不抛 ValueError。"""
        mock_llm_factory.return_value = _make_llm(
            {
                "needs_attention": True,
                "severity": "warning",
                "reasoning": "可疑",
                "suggested_action": "pause",
                "confidence": "high",  # 非数值
            }
        )
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10)
        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))

        verdict = monitor.check()

        assert verdict is not None
        assert verdict.confidence == 0.0
        assert verdict.needs_attention is True

    @patch("em_recon_agent.nodes.training_monitor.create_chat_model")
    def test_verbose_mode_logs_every_evaluation(
        self, mock_llm_factory: MagicMock, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """verbose 模式：即使无异常也记录评估结论（与 smart 差异化）。"""
        mock_llm_factory.return_value = _make_llm(_NORMAL_LLM_VERDICT)
        monitor = TrainingMonitor(tmp_path, total_epochs=10, monitor_pct=0.10, mode="verbose")
        append_metric(tmp_path, EpochMetric(epoch=1, train_loss=0.5))

        import logging

        with caplog.at_level(logging.INFO):
            verdict = monitor.check()

        assert verdict is not None
        assert "[monitor]" in caplog.text
