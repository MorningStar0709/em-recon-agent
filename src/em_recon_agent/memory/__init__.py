"""记忆子系统（叶子包）：SqliteStore 记忆库 + 运行案例/归档文档 schema + 检索/策展

记忆闭环：recall（检索+冷启动门控+中性参谋格式化）+ curator（RunCase 组装+质量门控+写入）。
注意 recall 与 curator 各有一个 derive_outcome（签名不同），故以子模块形式导出，
调用方用 memory.recall.derive_outcome / memory.curator.derive_outcome 显式区分。
"""

from em_recon_agent.memory import curator, recall
from em_recon_agent.memory.curator import build_run_case, memorize, should_memorize
from em_recon_agent.memory.recall import (
    RecallResult,
    format_oneliner,
    format_recall_block,
    recall_cases,
)
from em_recon_agent.memory.schema import (
    NS_ARCHIVE_REPORT,
    NS_ARCHIVE_RETRO,
    NS_EPISODIC,
    NS_SEMANTIC,
    ArchiveDoc,
    RunCase,
    TaskProfile,
)

__all__ = [
    "NS_ARCHIVE_REPORT",
    "NS_ARCHIVE_RETRO",
    "NS_EPISODIC",
    "NS_SEMANTIC",
    "ArchiveDoc",
    "RecallResult",
    "RunCase",
    "TaskProfile",
    "build_run_case",
    "curator",
    "format_oneliner",
    "format_recall_block",
    "memorize",
    "recall",
    "recall_cases",
    "should_memorize",
]
