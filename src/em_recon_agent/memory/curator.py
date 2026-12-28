"""运行案例策展：组装 RunCase + 质量门控 + 写入 episodic 库（叶子包）

质量门控原则：
- 执行完成 + 有可提取信号（指标或错误）才入库
- 失败案例同样记（携带最高价值的"问题+建议判断"）
"""

from __future__ import annotations

import logging

from langgraph.store.sqlite import SqliteStore

from em_recon_agent.memory.schema import NS_EPISODIC, RunCase, TaskProfile

logger = logging.getLogger(__name__)


def derive_outcome(*, metrics: dict, errors: list, verification_status: str | None) -> str:
    """有错误或验证失败 → failure；否则 success"""
    if errors or verification_status == "fail":
        return "failure"
    return "success"


def should_memorize(
    *, has_execution: bool, metrics: dict, errors: list, decision: str = "auto"
) -> tuple[bool, str]:
    """质量门控：执行完成 + 有可提取信号（指标/错误/用户决策）。失败案例同样记。

    用户已决策（accept/fine_tune）的运行也入库——覆盖无 evaluate 的成功运行
    （如 nnUNet 微调成功但无指标产出）。
    """
    if not has_execution:
        return False, "no execution performed"
    if metrics or errors:
        return True, "ok"
    if decision in ("accept", "fine_tune"):
        return True, "user-decided run"
    return False, "no metrics, no errors, no user decision"


def build_run_case(
    *,
    case_id: str,
    task_profile: TaskProfile,
    config: dict,
    metrics: dict,
    errors: list,
    review: dict,
    quality: dict,
) -> RunCase:
    """从原始字段组装 RunCase（六段式）"""
    return RunCase(
        case_id=case_id,
        task_profile=task_profile,
        config=config,
        metrics=metrics,
        errors=errors,
        review=review,
        quality=quality,
    )


def memorize(store: SqliteStore, case: RunCase) -> str:
    """写入 episodic 库（同 case_id 覆盖写），返回 case_id"""
    store.put(NS_EPISODIC, case.case_id, case.to_store_item())
    logger.info("Memorized run case: %s", case.case_id)
    return case.case_id
