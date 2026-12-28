"""记忆检索：相似案例召回 + 冷启动门控 + 中性参谋格式化（叶子包）

设计原则：
- 中性参谋口吻：摆事实 + 给判断，但不替用户下结论
- 成功 → 呈现结果（参照基准）；失败 → 呈现问题+建议判断（避坑指引）
- 冷启动门控：案例 < REFERENCE_THRESHOLD 时仅作"参考"，避免无轨迹时检索误导
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langgraph.store.sqlite import SqliteStore

from em_recon_agent.memory.schema import NS_EPISODIC, RunCase

logger = logging.getLogger(__name__)

REFERENCE_THRESHOLD = 10  # 案例数 < 此值 → 仅作"参考"级
_BROWSE_LIMIT = 100_000


@dataclass
class RecallResult:
    """检索结果：召回的案例 + 冷启动置信度分级"""

    query: str
    total: int  # episodic 库总案例数
    confidence: str  # "none" / "reference" / "advisory"
    cases: list[RunCase] = field(default_factory=list)


def derive_outcome(case: RunCase) -> str:
    """有 errors → failure；否则 success"""
    return "failure" if case.errors else "success"


def recall_cases(
    store: SqliteStore,
    query: str,
    *,
    top_k: int = 3,
    reference_threshold: int = REFERENCE_THRESHOLD,
) -> RecallResult:
    """从 episodic 库召回与 query 最相似的 top_k 个案例，附冷启动置信度。

    confidence 三档：
    - "none": 库空（0 案例），不呈现
    - "reference": 案例不足（< threshold），仅供参考
    - "advisory": 案例充足（>= threshold），可作建议
    """
    total = len(store.search(NS_EPISODIC, limit=_BROWSE_LIMIT))
    if total == 0:
        return RecallResult(query=query, total=0, confidence="none")
    hits = store.search(NS_EPISODIC, query=query, limit=top_k)
    cases = [RunCase.from_store_item(h.value) for h in hits]
    confidence = "reference" if total < reference_threshold else "advisory"
    return RecallResult(query=query, total=total, confidence=confidence, cases=cases)


def format_oneliner(case: RunCase) -> str:
    """单案例压缩为一句话：成功→结果指标（+经验）；失败→问题+建议判断"""
    cfg = case.config.get("model", "?")
    if derive_outcome(case) == "success":
        metric = ", ".join(f"{k}={v}" for k, v in list(case.metrics.items())[:2]) or "无指标"
        line = f"✅ [{cfg}] → {metric}"
        lessons = case.quality.get("lessons") or []
        if lessons:
            line += f" ｜经验: {lessons[0]}"
        return line
    err = case.errors[0] if case.errors else {}
    hint = (err.get("hints") or ["无建议"])[0]
    return f"⚠ [{cfg}] → {err.get('type', '错误')} | 判断: {hint}"


def format_recall_block(result: RecallResult) -> str:
    """中性参谋口吻的呈现区块：按 outcome 分两栏，标注置信度与决策权归属"""
    if result.confidence == "none":
        return ""
    note = "（历史案例不足，仅供参考）" if result.confidence == "reference" else ""
    succ = [format_oneliner(c) for c in result.cases if derive_outcome(c) == "success"]
    fail = [format_oneliner(c) for c in result.cases if derive_outcome(c) == "failure"]
    lines = [f"历史经验参考{note}（最终由您决策）："]
    if succ:
        lines.append("成功经验（参照基准）:")
        lines.extend(f"  {s}" for s in succ)
    if fail:
        lines.append("失败教训（避坑指引）:")
        lines.extend(f"  {f}" for f in fail)
    return "\n".join(lines)
