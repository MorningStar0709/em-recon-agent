"""记忆子系统数据模型：RunCase（运行案例）与 ArchiveDoc（归档文档条目）

约束：叶子包，不 import 其他项目包；value 全部为 JSON 可序列化结构。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# ===== namespace 常量（store 前缀 tuple） =====
NS_EPISODIC = ("em_recon", "episodic")
NS_SEMANTIC = ("em_recon", "semantic")
NS_ARCHIVE_RETRO = ("em_recon", "archive", "retrospectives")
NS_ARCHIVE_REPORT = ("em_recon", "archive", "reports")


@dataclass
class TaskProfile:
    """任务画像（检索键）：任务类型、数据模态、目标结构、数据特征"""

    type: str
    modality: str
    target_structure: str
    data_features: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunCase:
    """运行案例（Episodic 记忆条目）：一次分割/重建任务的完整记录

    六段式：task_profile / config / metrics / errors / review / quality
    """

    case_id: str
    task_profile: TaskProfile
    version: int = 1
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)
    review: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)

    def search_text(self) -> str:
        """生成供 embedding 的检索文本（以数据特征为中心）。

        以训练数据特征为核心：任务类型/目标结构/模态 + 数据集与关键数据特征
        （dataset/volumes/shape/gt_available/resolution）+ 模型名，
        使语义检索能按“数据相似度”召回历史实验。
        """
        tp = self.task_profile
        parts = [tp.type, tp.target_structure, tp.modality]
        df = tp.data_features or {}
        if df.get("dataset"):
            parts.append(str(df["dataset"]))
        for k in ("volumes", "shape", "gt_available", "resolution", "task_kind"):
            if k in df:
                parts.append(f"{k}={df[k]}")
        parts.append(str(self.config.get("model", "")))
        return " ".join(str(p) for p in parts if p)

    def to_store_item(self) -> dict[str, Any]:
        """序列化为 store.put 的 value（含 text 字段供 embedding 索引）"""
        return {
            "text": self.search_text(),
            "case_id": self.case_id,
            "version": self.version,
            "task_profile": asdict(self.task_profile),
            "config": self.config,
            "metrics": self.metrics,
            "errors": self.errors,
            "review": self.review,
            "quality": self.quality,
        }

    @classmethod
    def from_store_item(cls, item: dict[str, Any]) -> RunCase:
        """从 store value 反序列化"""
        return cls(
            case_id=item["case_id"],
            version=item.get("version", 1),
            task_profile=TaskProfile(**item["task_profile"]),
            config=item.get("config", {}),
            metrics=item.get("metrics", {}),
            errors=item.get("errors", []),
            review=item.get("review", {}),
            quality=item.get("quality", {}),
        )


@dataclass
class ArchiveDoc:
    """归档文档条目（历史 markdown 的一个章节切块）"""

    text: str
    source: str  # 来源文件名
    section: str  # 章节标题
    doc_type: str  # retrospective / report
    date: str  # YYYY-MM-DD（无法提取时为空串）

    def to_store_item(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "source": self.source,
            "section": self.section,
            "doc_type": self.doc_type,
            "date": self.date,
        }
