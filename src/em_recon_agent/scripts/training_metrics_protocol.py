"""训练 metrics 流协议：训练子进程与编排器之间的文件通信约定。

文件布局（control_dir 下）：
- metrics.jsonl: 每个 epoch 一行 JSON（EpochMetric），由训练子进程追加
- status.json: 当前训练状态（TrainingStatus），原子写入（write-tmp → rename）
- stop.flag / pause.flag: 控制信号（见 training_control.py）

子进程约定：
- 每个 epoch 追加一行 metrics.jsonl
- status.json 至少每 60 秒刷新一次（心跳）——编排器以 mtime 判定存活，
  长 epoch（>60s）期间也须周期性 touch/重写 status.json，否则会被误判失联

读端容忍：半写行跳过、损坏 JSON 返回 None（缓解 Windows 文件锁竞态）。
写端容错：os.replace 对并发 reader 的 PermissionError 做有限重试。
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

METRICS_FILENAME = "metrics.jsonl"
STATUS_FILENAME = "status.json"


@dataclass
class EpochMetric:
    """单个 epoch 的训练指标（metrics.jsonl 一行）。"""

    epoch: int
    train_loss: float
    val_loss: float | None = None
    lr: float = 0.0
    elapsed_seconds: float = 0.0


@dataclass
class TrainingStatus:
    """训练状态快照（status.json）。"""

    state: str  # "TRAINING" | "PAUSED" | "STOPPED" | "COMPLETED" | "FAILED"
    epoch: int
    total_epochs: int
    step: int = 0
    timestamp: str = ""
    checkpoint_path: str = ""


def append_metric(control_dir: str | Path, metric: EpochMetric) -> None:
    """向 metrics.jsonl 追加一行指标记录。"""
    path = Path(control_dir)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / METRICS_FILENAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(metric), ensure_ascii=False) + "\n")


def read_metrics(control_dir: str | Path) -> list[EpochMetric]:
    """读取全部指标记录，跳过半写/损坏行。"""
    metrics_file = Path(control_dir) / METRICS_FILENAME
    if not metrics_file.is_file():
        return []

    metrics: list[EpochMetric] = []
    try:
        with open(metrics_file, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    metrics.append(EpochMetric(**data))
                except (json.JSONDecodeError, TypeError, KeyError) as e:
                    logger.debug("Skip malformed metrics line %d: %s", line_no, e)
    except OSError as e:
        # is_file() 与 open() 之间存在竞态（文件被清理/瞬时锁），返回已解析部分
        logger.debug("Failed to read metrics.jsonl: %s", e)
    return metrics


def write_status(control_dir: str | Path, status: TrainingStatus) -> None:
    """原子写入 status.json（write-tmp → rename，避免半写文件）。"""
    path = Path(control_dir)
    path.mkdir(parents=True, exist_ok=True)
    if not status.timestamp:
        status.timestamp = datetime.now(UTC).isoformat()

    tmp_file = path / (STATUS_FILENAME + ".tmp")
    tmp_file.write_text(json.dumps(asdict(status), ensure_ascii=False, indent=2), encoding="utf-8")
    _replace_with_retry(tmp_file, path / STATUS_FILENAME)


def _replace_with_retry(src: Path, dst: Path, attempts: int = 5) -> None:
    """os.replace 带指数退避重试。

    Windows 上 open() 不授予 FILE_SHARE_DELETE：监测进程每 5s 轮询读取
    status.json 时 os.replace 会抛 PermissionError (WinError 32)，需要重试
    （杀软/索引服务扫描 tmp 文件会放大该窗口）。
    """
    delay = 0.1
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2


def read_status(control_dir: str | Path) -> TrainingStatus | None:
    """读取 status.json；文件缺失或损坏（写入中）返回 None。"""
    status_file = Path(control_dir) / STATUS_FILENAME
    if not status_file.is_file():
        return None
    try:
        data = json.loads(status_file.read_text(encoding="utf-8"))
        return TrainingStatus(**data)
    except (json.JSONDecodeError, TypeError, KeyError, OSError) as e:
        logger.debug("Failed to read status.json: %s", e)
        return None
