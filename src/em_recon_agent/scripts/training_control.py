"""训练文件信号控制通道：编排器 → 训练子进程的单向控制 + 存活探测。

信号文件（control_dir 下）：
- stop.flag: 请求训练子进程安全停止
- pause.flag: 请求训练子进程在 epoch 边界暂停
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from em_recon_agent.scripts.training_metrics_protocol import (
    STATUS_FILENAME,
    TrainingStatus,
    read_status,
)

logger = logging.getLogger(__name__)

_STOP_FLAG = "stop.flag"
_PAUSE_FLAG = "pause.flag"

# 终态：不再视为存活
_TERMINAL_STATES = {"COMPLETED", "STOPPED", "FAILED"}


class TrainingController:
    """训练控制通道：写信号文件 + 读状态 + 存活探测。"""

    def __init__(self, control_dir: str | Path) -> None:
        self.control_dir = Path(control_dir)

    def send_stop(self) -> None:
        """请求训练子进程安全停止（同时解除暂停信号，stop 语义优先于 pause）。

        清除 pause.flag 的原因：is_alive() 对暂停中的训练恒返回存活，
        若 stop 后 pause.flag 残留，停止等待循环会无谓打满超时窗口。
        """
        (self.control_dir / _PAUSE_FLAG).unlink(missing_ok=True)
        self._touch(_STOP_FLAG)
        logger.info("Sent stop signal to %s", self.control_dir)

    def send_pause(self) -> None:
        """请求训练子进程在 epoch 边界暂停。"""
        self._touch(_PAUSE_FLAG)
        logger.info("Sent pause signal to %s", self.control_dir)

    def send_resume(self) -> None:
        """解除暂停信号（幂等）。"""
        (self.control_dir / _PAUSE_FLAG).unlink(missing_ok=True)
        logger.info("Sent resume signal to %s", self.control_dir)

    def read_status(self) -> TrainingStatus | None:
        """读取训练状态快照。"""
        return read_status(self.control_dir)

    def is_alive(self, timeout_seconds: int = 60) -> bool:
        """训练子进程是否存活。

        判定：status.json 存在 + 非终态 + 时间戳新鲜（mtime 在 timeout 内）。
        暂停中的训练（pause.flag 存在）视为存活（暂停期间状态可能停止更新）。
        """
        status_file = self.control_dir / STATUS_FILENAME
        if not status_file.is_file():
            return False

        status = read_status(self.control_dir)
        if status is None:
            # 状态文件读取失败（可能正在写入），保守视为存活
            return True
        if status.state in _TERMINAL_STATES:
            return False
        if (self.control_dir / _PAUSE_FLAG).is_file():
            return True
        age = time.time() - status_file.stat().st_mtime
        return age <= timeout_seconds

    def _touch(self, name: str) -> None:
        self.control_dir.mkdir(parents=True, exist_ok=True)
        (self.control_dir / name).touch()
