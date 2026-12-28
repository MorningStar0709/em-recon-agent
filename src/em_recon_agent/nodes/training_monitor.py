"""训练监测协程：按百分比进度读取 metrics → 程序化预检 → LLM 趋势判断。

触发策略：
- 进度触发：进度每推进 monitor_pct（默认 10%）触发一次评估
- 时间兜底：超过 15 分钟未触发时强制评估（防止 metrics 流中断导致失监）
- silent 模式：完全不触发
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from em_recon_agent.llm import create_chat_model
from em_recon_agent.nodes.structure_audit_llm import coerce_bool, coerce_float, extract_json
from em_recon_agent.scripts.training_metrics_protocol import EpochMetric, read_metrics

logger = logging.getLogger(__name__)

MONITOR_PROMPT = """你是训练过程监控专家。以下是模型训练的近期指标：
{metrics_json}

当前进度: {progress:.1%}（{current_epoch}/{total_epochs} epochs）

请判断训练趋势是否健康，仅返回 JSON（不要输出其他文字）：
{{"needs_attention": true/false, "severity": "info|warning|critical",
  "reasoning": "一句话理由", "suggested_action": "continue|pause|stop",
  "confidence": 0.0-1.0}}

判断参考：loss 应总体下降；val_loss 持续上升提示过拟合；loss 暴涨/NaN 提示发散。"""

# 时间兜底：超过该间隔未触发则强制评估
_TIME_FALLBACK_SECONDS = 900


@dataclass
class MonitorVerdict:
    """监测评估结论。"""

    needs_attention: bool
    severity: str  # "info" | "warning" | "critical"
    reasoning: str
    suggested_action: str  # "continue" | "pause" | "stop"
    confidence: float
    progress_pct: float
    metrics_snapshot: dict[str, Any] = field(default_factory=dict)


class TrainingMonitor:
    """训练监测协程：按百分比进度触发训练趋势评估。"""

    def __init__(
        self,
        control_dir: str | Path,
        total_epochs: int,
        monitor_pct: float = 0.10,
        mode: str = "smart",
    ) -> None:
        if not 0 < monitor_pct <= 1:
            # 0/负数会导致每次轮询都触发 LLM 调用（费用风暴）
            raise ValueError(f"monitor_pct must be in (0, 1], got {monitor_pct}")
        self.control_dir = Path(control_dir)
        self.total_epochs = max(total_epochs, 1)
        self.monitor_pct = monitor_pct
        self.mode = mode
        self._last_trigger_pct = 0.0
        self._last_trigger_time = time.time()

    def check(self) -> MonitorVerdict | None:
        """检查是否需要触发评估。返回 None 表示本次无需评估。"""
        if self.mode == "silent":
            return None

        metrics = read_metrics(self.control_dir)
        progress = len(metrics) / self.total_epochs

        due_by_progress = (progress - self._last_trigger_pct) >= self.monitor_pct - 1e-9
        due_by_time = (time.time() - self._last_trigger_time) >= _TIME_FALLBACK_SECONDS
        if not (due_by_progress or due_by_time):
            return None

        self._last_trigger_pct = progress
        self._last_trigger_time = time.time()
        verdict = self._evaluate(metrics, progress)
        if self.mode == "verbose":
            # verbose：每次触发都记录评估结论（smart 仅在异常时由 trainer 输出）
            logger.info(
                "[monitor] progress=%.1f%% severity=%s needs_attention=%s: %s",
                progress * 100,
                verdict.severity,
                verdict.needs_attention,
                verdict.reasoning,
            )
        return verdict

    def _evaluate(self, metrics: list[EpochMetric], progress: float) -> MonitorVerdict:
        """程序化预检 + LLM 趋势判断。"""
        snapshot = self._snapshot(metrics, progress)

        # 程序化预检：NaN/Inf loss → 直接 critical，不依赖 LLM
        if metrics:
            latest = metrics[-1]
            if math.isnan(latest.train_loss) or math.isinf(latest.train_loss):
                bad_value = "NaN" if math.isnan(latest.train_loss) else "Inf"
                return MonitorVerdict(
                    needs_attention=True,
                    severity="critical",
                    reasoning=f"train_loss is {bad_value} at epoch {latest.epoch}",
                    suggested_action="stop",
                    confidence=1.0,
                    progress_pct=progress,
                    metrics_snapshot=snapshot,
                )

        model = create_chat_model()
        if model is None:
            return MonitorVerdict(
                needs_attention=False,
                severity="info",
                reasoning="LLM unavailable, programmatic checks only",
                suggested_action="continue",
                confidence=0.0,
                progress_pct=progress,
                metrics_snapshot=snapshot,
            )

        prompt = MONITOR_PROMPT.format(
            metrics_json=json.dumps(snapshot["recent_metrics"], ensure_ascii=False, default=str),
            progress=progress,
            current_epoch=snapshot["current_epoch"],
            total_epochs=self.total_epochs,
        )
        try:
            response = model.invoke(prompt)
            content = (
                response.content if isinstance(response.content, str) else str(response.content)
            )
            logger.info("LLM raw response:\n%s", content)
            parsed = extract_json(content)
        except Exception as e:
            # 解析失败降级为需要人工复核（宁可误报不可漏判）
            logger.warning("Monitor LLM output parse failed: %s", e)
            return MonitorVerdict(
                needs_attention=True,
                severity="warning",
                reasoning=f"LLM output parse failed: {e}",
                suggested_action="pause",
                confidence=0.0,
                progress_pct=progress,
                metrics_snapshot=snapshot,
            )

        # 字段级类型收敛：LLM 脏数据（字符串布尔/非数值置信度）不得穿透
        return MonitorVerdict(
            needs_attention=coerce_bool(parsed.get("needs_attention", False)),
            severity=str(parsed.get("severity", "info")),
            reasoning=str(parsed.get("reasoning", "")),
            suggested_action=str(parsed.get("suggested_action", "continue")),
            confidence=coerce_float(parsed.get("confidence", 0.0)),
            progress_pct=progress,
            metrics_snapshot=snapshot,
        )

    def _snapshot(self, metrics: list[EpochMetric], progress: float) -> dict[str, Any]:
        """构建指标快照（最近 10 条 + 当前进度）。"""
        recent = metrics[-10:]
        return {
            "current_epoch": metrics[-1].epoch if metrics else 0,
            "progress_pct": round(progress, 4),
            "total_records": len(metrics),
            "recent_metrics": [
                {
                    "epoch": m.epoch,
                    "train_loss": m.train_loss,
                    "val_loss": m.val_loss,
                    "lr": m.lr,
                }
                for m in recent
            ],
        }
