"""Trainer Node：用户授权的模型微调 + 训练过程智能监控。

监测模式（monitor_mode != "silent"）：
- adapter 支持 fine_tune_async 时，启动子进程后进入监测循环
- TrainingMonitor 按百分比进度评估训练趋势
- 异常时写 pause.flag 并返回 training_alert（由 training_review 节点 interrupt 用户）
- 用户 continue → 重接管进行中的训练；stop → 写 stop.flag 并收集结果

注意：interrupt 语义下节点重入会从头执行，因此 trainer 节点内不直接调 interrupt()，
保持与 human_review 相同的"纯节点 interrupt"约定。
"""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from em_recon_agent.defaults import get_project_path
from em_recon_agent.nodes.evaluator import _resolve_gt_path
from em_recon_agent.nodes.training_monitor import TrainingMonitor
from em_recon_agent.scripts.training_control import TrainingController
from em_recon_agent.state import AgentState, StepResult
from em_recon_agent.tools.base import ToolResult, classify_error
from em_recon_agent.tools.factory import get_adapter

logger = logging.getLogger(__name__)

# 监测循环轮询间隔（秒）
_POLL_INTERVAL = 5
# 用户 stop 后等待子进程退出的最长时间（秒）
_STOP_WAIT_SECONDS = 60
# 重接管模式下判定存活的超时窗口（秒）
_REATTACH_ALIVE_TIMEOUT = 300

# 新训练启动前清理的旧文件
_STALE_FILES = ("stop.flag", "pause.flag", "trainer.pid", "metrics.jsonl", "status.json")


def _default_control_dir() -> Path:
    """默认训练控制目录（按时间戳隔离，避免并发会话互相清除协议文件）。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return get_project_path(f"outputs/training_control/{stamp}")


def _clear_stale_flags(control_dir: Path) -> None:
    """清理上一次训练遗留的控制/状态文件，保证新训练从干净状态开始。"""
    for name in _STALE_FILES:
        (control_dir / name).unlink(missing_ok=True)


def _collect_async_result(
    proc: subprocess.Popen,
    controller: TrainingController,
    wait_timeout: float | None = None,
) -> ToolResult:
    """收集异步训练子进程结果（启动模式）。

    wait_timeout: 等待子进程退出的上限（秒）；超时后强杀并按 TIMEOUT 上报。
    训练自然结束路径传 None（不限时）。
    """
    killed = False
    try:
        exit_code = proc.wait(timeout=wait_timeout)
    except subprocess.TimeoutExpired:
        logger.warning("Training process did not exit within %ss, killing", wait_timeout)
        proc.kill()
        exit_code = proc.wait()
        killed = True

    stdout = proc.stdout.read() if proc.stdout else ""
    stderr = proc.stderr.read() if proc.stderr else ""
    error_code, retryable, hints = classify_error(exit_code, stderr)
    if killed:
        stderr = (stderr + "\nProcess killed after stop timeout").strip()
        error_code, retryable = "TIMEOUT", True
        hints = [*hints, "Process did not respond to stop signal, killed"]

    outputs: dict[str, Any] = {"control_dir": str(controller.control_dir)}
    status = controller.read_status()
    if status and status.checkpoint_path:
        outputs["checkpoint"] = status.checkpoint_path

    return ToolResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        outputs=outputs,
        retryable=retryable,
        error_code=error_code,
        hints=hints,
    )


def _collect_reattach_result(controller: TrainingController) -> ToolResult:
    """收集重接管训练结果（无 Popen 句柄，从 status.json 推断）。"""
    status = controller.read_status()
    outputs: dict[str, Any] = {"control_dir": str(controller.control_dir)}
    if status and status.checkpoint_path:
        outputs["checkpoint"] = status.checkpoint_path

    if status is None:
        return ToolResult(
            exit_code=1,
            stderr="Training status lost (status.json unreadable)",
            error_code="CRASH",
            outputs=outputs,
            hints=["Check training subprocess logs"],
        )
    if status.state == "COMPLETED":
        return ToolResult(exit_code=0, stdout="Training completed", outputs=outputs)
    if status.state == "STOPPED":
        outputs["training_stopped"] = True
        return ToolResult(exit_code=0, stdout="Training stopped", outputs=outputs)
    return ToolResult(
        exit_code=1,
        stderr=f"Training process lost contact (last state: {status.state}, epoch {status.epoch})",
        error_code="TIMEOUT",
        retryable=True,
        outputs=outputs,
        hints=["Check training subprocess logs", "Re-run fine-tune if process died"],
    )


def _wait_for_stop(
    controller: TrainingController, timeout_seconds: float | None = None
) -> bool:
    """等待训练子进程停止（stop.flag 已发送）。返回 True = 已停止。

    timeout_seconds 运行时读取模块常量（保证测试可 patch _STOP_WAIT_SECONDS）。
    """
    if timeout_seconds is None:
        timeout_seconds = _STOP_WAIT_SECONDS
    deadline = time.time() + timeout_seconds
    while controller.is_alive() and time.time() < deadline:
        time.sleep(2)
    return not controller.is_alive()


def _handle_user_stop(control_dir: Path) -> tuple[ToolResult, dict[str, Any]]:
    """处理用户 stop 决策：写 stop.flag 并等待子进程退出。

    超时未停止时如实上报 TIMEOUT（不假报成功——子进程可能仍在占用 GPU）。
    """
    controller = TrainingController(control_dir)
    controller.send_stop()

    stopped = _wait_for_stop(controller)
    status = controller.read_status()
    outputs: dict[str, Any] = {"training_stopped": stopped, "control_dir": str(control_dir)}
    if status and status.checkpoint_path:
        outputs["checkpoint"] = status.checkpoint_path

    if not stopped:
        result = ToolResult(
            exit_code=1,
            stderr=(
                f"Training did not stop within {_STOP_WAIT_SECONDS}s "
                "(process may still be running)"
            ),
            error_code="TIMEOUT",
            retryable=True,
            outputs=outputs,
            hints=["Check training subprocess and stop it manually if needed"],
        )
        alert: dict[str, Any] = {
            "stopped": False,
            "awaiting_decision": False,
            "stop_reason": "user",
        }
        return result, alert

    result = ToolResult(exit_code=0, stdout="Training stopped by user", outputs=outputs)
    alert = {"stopped": True, "awaiting_decision": False, "stop_reason": "user"}
    return result, alert


def _fine_tune_monitored(
    adapter: Any,
    train_args: dict[str, Any],
    state: AgentState,
    control_dir: Path,
) -> tuple[ToolResult | None, dict[str, Any] | None]:
    """监测模式微调。

    Returns:
        (result, alert)：
        - alert 含 awaiting_decision=True → 训练已暂停，等待 training_review 用户决策（result=None）
        - alert 含 stopped=True → 已自动停止
        - alert=None → 训练正常结束
    """
    controller = TrainingController(control_dir)
    total_epochs = int(train_args.get("epochs", 50))
    monitor = TrainingMonitor(
        control_dir,
        total_epochs,
        monitor_pct=float(state.get("monitor_pct", 0.10)),
        mode=str(state.get("monitor_mode", "smart")),
    )
    auto_stop_threshold = float(state.get("auto_stop_threshold", 0.9))

    proc: subprocess.Popen | None = None
    is_running: Any
    if state.get("training_decision") == "continue":
        if not controller.is_alive(_REATTACH_ALIVE_TIMEOUT):
            logger.warning("Training no longer alive at resume, collecting last status")
            return _collect_reattach_result(controller), None
        logger.info("Reattaching to running training (control_dir=%s)", control_dir)
        controller.send_resume()
        is_running = lambda: controller.is_alive(_REATTACH_ALIVE_TIMEOUT)  # noqa: E731
    else:
        _clear_stale_flags(control_dir)
        try:
            proc = adapter.fine_tune_async(train_args, control_dir=control_dir)
        except OSError as e:
            # 启动失败（conda 缺失/可执行文件不存在等）：回退同步路径（有完整错误信封）
            logger.warning("fine_tune_async failed to start (%s), falling back to sync mode", e)
            return adapter.fine_tune(train_args), None
        if proc is None:
            logger.info("Adapter does not support async fine-tune, falling back to sync mode")
            return adapter.fine_tune(train_args), None
        control_dir.mkdir(parents=True, exist_ok=True)
        (control_dir / "trainer.pid").write_text(str(proc.pid), encoding="utf-8")
        logger.info("Async fine-tune started: pid=%d, control_dir=%s", proc.pid, control_dir)
        is_running = lambda: proc.poll() is None  # noqa: E731

    while is_running():
        verdict = monitor.check()
        if verdict and verdict.needs_attention:
            controller.send_pause()
            alert: dict[str, Any] = asdict(verdict) | {"control_dir": str(control_dir)}
            if verdict.suggested_action == "stop" and verdict.confidence >= auto_stop_threshold:
                logger.warning("Auto-stopping training: %s", verdict.reasoning)
                controller.send_stop()
                if proc:
                    # 启动模式：有 Popen 句柄，限时等待后强杀
                    result = _collect_async_result(
                        proc, controller, wait_timeout=_STOP_WAIT_SECONDS
                    )
                else:
                    # 重接管模式：子进程只能在 epoch 边界响应 stop.flag，先等待再收集
                    # （立即读 status 必然仍是 TRAINING，会被误判为失联 TIMEOUT）
                    _wait_for_stop(controller)
                    result = _collect_reattach_result(controller)
                result.outputs["training_stopped"] = True
                alert |= {"awaiting_decision": False, "stopped": True, "stop_reason": "auto_stop"}
                return result, alert
            alert["awaiting_decision"] = True
            return None, alert
        time.sleep(_POLL_INTERVAL)

    result = (
        _collect_async_result(proc, controller) if proc else _collect_reattach_result(controller)
    )
    return result, None


def _build_updates(
    tool_name: str,
    result: ToolResult,
    alert: dict[str, Any] | None = None,
    clear_decision: bool = False,
    control_dir: Path | None = None,
) -> dict[str, Any]:
    """构建 trainer 节点的 state 更新。"""
    step = StepResult(
        tool=tool_name,
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
        outputs=result.outputs,
        retryable=result.retryable,
        error_code=result.error_code,
        hints=result.hints,
    )
    updates: dict[str, Any] = {"execution_steps": [step], "training_alert": alert}
    if clear_decision:
        updates["training_decision"] = None
    if control_dir is not None:
        # 写回 control_dir：interrupt 重入（stop/continue）时必须复用同一目录
        updates["training_control_dir"] = str(control_dir)
    if result.ok and "checkpoint" in result.outputs:
        updates["checkpoint"] = result.outputs["checkpoint"]
        logger.info("Fine-tuning complete, new checkpoint: %s", result.outputs["checkpoint"])
    return updates


def trainer_node(state: AgentState) -> dict[str, Any]:
    """训练器 Node：执行用户授权的微调（可选训练过程监控）。"""
    logger.info("entering trainer_node")

    tool_group = state.get("selected_tool_group", "")
    if not tool_group or tool_group == "none":
        logger.error("No tool group selected for training")
        return {
            "execution_steps": [
                StepResult(
                    tool="trainer",
                    exit_code=1,
                    error_code="CRASH",
                    stderr="No tool group selected for training",
                )
            ],
        }

    try:
        adapter = get_adapter(tool_group)
    except ValueError as e:
        logger.error("Failed to get adapter for training: %s", e)
        return {
            "execution_steps": [
                StepResult(
                    tool="trainer",
                    exit_code=1,
                    error_code="CRASH",
                    stderr=str(e),
                )
            ],
        }

    # 检查 adapter 是否支持微调
    if not adapter.supports_fine_tune:
        logger.warning("Adapter '%s' does not support fine-tuning", adapter.name)
        return {
            "execution_steps": [
                StepResult(
                    tool=adapter.name,
                    exit_code=1,
                    error_code="CRASH",
                    stderr=f"{adapter.name}: fine-tuning not supported",
                    hints=["This adapter does not support fine-tuning"],
                )
            ],
        }

    # 构建训练参数（GT 路径：显式指定 > 自动发现 > data_path 兖底）
    gt_path = _resolve_gt_path(state) or state.get("data_path", "")
    train_args: dict[str, Any] = {
        "data_path": state.get("data_path", ""),
        "gt_path": gt_path,
    }

    # 合并 state 中的微调参数（由 human_review/CLI 注入）
    finetune_args = state.get("finetune_args", {})
    if finetune_args:
        train_args.update(finetune_args)

    # checkpoint 回传：将当前 checkpoint 作为 pretrained_path 默认值
    if "pretrained_path" not in train_args and state.get("checkpoint"):
        train_args["pretrained_path"] = state["checkpoint"]

    # dry-run 模式：跳过实际训练
    if state.get("dry_run", False):
        logger.info("DRY-RUN: skipping fine-tuning")
        return {
            "execution_steps": [
                StepResult(
                    tool=adapter.name,
                    exit_code=0,
                    stdout="[dry-run] fine-tuning skipped",
                    outputs={"dry_run": True, "checkpoint": "mock_checkpoint.pth"},
                )
            ],
        }

    monitor_mode = str(state.get("monitor_mode", "silent"))
    control_dir = Path(state.get("training_control_dir") or _default_control_dir())
    decision = state.get("training_decision")

    # 用户决策重入：停止训练
    if decision == "stop":
        stop_result, stop_alert = _handle_user_stop(control_dir)
        return _build_updates(
            adapter.name,
            stop_result,
            alert=stop_alert,
            clear_decision=True,
            control_dir=control_dir,
        )

    # 同步模式（默认；monitor_mode == "silent"）
    if monitor_mode == "silent":
        logger.info("Starting fine-tuning with adapter '%s' (sync mode)", adapter.name)
        sync_result = adapter.fine_tune(train_args)
        return _build_updates(adapter.name, sync_result)

    # 监测模式（含 continue 重接管）
    logger.info("Starting fine-tuning with adapter '%s' (monitored mode)", adapter.name)
    result, alert = _fine_tune_monitored(adapter, train_args, state, control_dir)

    # 训练暂停等待用户决策：不记录执行步骤
    if alert and alert.get("awaiting_decision"):
        return {"training_alert": alert, "training_control_dir": str(control_dir)}

    assert result is not None  # 非 awaiting 分支 result 必存在
    return _build_updates(
        adapter.name,
        result,
        alert=alert,
        clear_decision=(decision == "continue"),
        control_dir=control_dir,
    )


def route_after_trainer(state: AgentState) -> str:
    """路由条件：trainer 之后的条件边。"""
    alert = state.get("training_alert")
    if alert:
        if alert.get("awaiting_decision"):
            return "training_review"
        if alert.get("stopped"):
            return "presenter"
    return "executor"
