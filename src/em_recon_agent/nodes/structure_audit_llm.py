"""LLM 综合审计：基于程序化结构指标的自然语言判断。

三层决策模型：程序化指标（structure_auditor）→ LLM 综合审计（本模块）→ 用户决策（human_review）。
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from em_recon_agent.llm import create_chat_model
from em_recon_agent.scripts.structure_auditor import audit_structure

logger = logging.getLogger(__name__)

AUDIT_PROMPT = """你是 EM 分割结果审计专家。以下是程序化计算的指标：
{metrics_json}

请判断分割结果是否可用，仅返回 JSON（不要输出其他文字）：
{{"verdict": "usable|questionable|unusable", "confidence": 0.0-1.0,
  "reasoning": "一句话理由", "flags": ["异常项列表"]}}

参考范围（线粒体）：体积 0.05-0.5 μm³，genus 通常=0，不确定度<10%。"""

_DEFAULT_DECISION: dict[str, Any] = {
    "verdict": "unknown",
    "confidence": 0.0,
    "reasoning": "",
    "flags": [],
}


def extract_json(text: str) -> dict[str, Any]:
    """从 LLM 输出提取 JSON 对象（容忍 markdown code fence）。

    公开函数：structure_audit_llm 与 training_monitor 共享的 LLM 输出解析工具。
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"LLM output is not a JSON object: {type(parsed)}")
    return parsed


def coerce_float(value: Any) -> float:
    """安全转换数值（LLM 可能返回 "high" 等非数值字符串）。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def coerce_bool(value: Any) -> bool:
    """严格布尔解析（LLM 可能返回字符串 "false"，bool("false") 恒 True）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _coerce_decision(parsed: dict[str, Any]) -> dict[str, Any]:
    """对 LLM 原始输出做字段级类型收敛，防止脏数据穿透到下游 float()/路由。"""
    merged = {**_DEFAULT_DECISION, **parsed}
    flags = merged.get("flags")
    return {
        "verdict": str(merged.get("verdict", "unknown")),
        "confidence": coerce_float(merged.get("confidence", 0.0)),
        "reasoning": str(merged.get("reasoning", "")),
        "flags": flags if isinstance(flags, list) else [],
    }


def run_llm_audit(audit_metrics: dict[str, Any]) -> dict[str, Any]:
    """调 LLM 对程序化审计指标做综合判断。

    LLM 不可用或输出解析失败时降级：llm_available=False，调用方应仅使用程序化指标
    并将结果标记为需要人工复核（解析失败时的回退方案）。

    Args:
        audit_metrics: audit_structure() 输出的审计报告。

    Returns:
        结构化 decision：verdict / confidence / reasoning / flags / llm_available。
    """
    model = create_chat_model()
    if model is None:
        return {
            **_DEFAULT_DECISION,
            "llm_available": False,
            "reasoning": "LLM not configured",
        }

    prompt = AUDIT_PROMPT.format(
        metrics_json=json.dumps(audit_metrics, indent=2, ensure_ascii=False, default=str)
    )
    try:
        response = model.invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)
        logger.info("LLM raw response:\n%s", content)
        parsed = extract_json(content)
        return {**_coerce_decision(parsed), "llm_available": True}
    except Exception as e:
        logger.warning("LLM audit failed, falling back to programmatic metrics only: %s", e)
        return {
            **_DEFAULT_DECISION,
            "llm_available": False,
            "reasoning": f"LLM error: {e}",
        }


def audit_prediction(
    pred_path: str | Path,
    resolution: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """对预测概率图执行"程序化审计 + LLM 综合判断"完整链路。

    Returns:
        {"programmatic": audit_structure 结果, "llm_decision": run_llm_audit 结果}
    """
    programmatic = audit_structure(pred_path, resolution=resolution)
    if "error" in programmatic:
        return {
            "programmatic": programmatic,
            "llm_decision": {
                **_DEFAULT_DECISION,
                "llm_available": False,
                "reasoning": f"Audit failed: {programmatic['error']}",
            },
        }
    llm_decision = run_llm_audit(programmatic)
    return {"programmatic": programmatic, "llm_decision": llm_decision}
