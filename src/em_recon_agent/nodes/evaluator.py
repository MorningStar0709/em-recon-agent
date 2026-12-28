"""Evaluator Node：程序化质量评估。

职责分离：
- Verifier 管"执行成功否"（exit_code、输出存在性）
- Evaluator 管"结果质量如何"（领域指标、是否需要用户确认）
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from em_recon_agent.defaults import resolve_config_file
from em_recon_agent.nodes.structure_audit_llm import audit_prediction, coerce_float
from em_recon_agent.state import AgentState
from em_recon_agent.tools.factory import get_adapter

logger = logging.getLogger(__name__)

# GT 自动发现：同级目录下常见的标注子目录名
_GT_DIR_NAMES = ("Mito", "Labels", "labels", "mito", "GT", "gt", "ground_truth")

# 预测概率图候选 outputs 键
_PRED_OUTPUT_KEYS = ("output_path", "prediction_path", "pred_path")


def _resolve_gt_path(state: AgentState) -> str | None:
    """解析 GT 路径：优先 state["gt_path"]，其次自动发现同级目录。"""
    # 优先：显式指定
    gt_path = state.get("gt_path")
    if gt_path and Path(gt_path).is_dir():
        return gt_path

    # 自动发现：data_path 的同级目录下查找常见 GT 子目录
    data_path = state.get("data_path", "")
    if not data_path:
        return None

    parent = Path(data_path).parent
    for name in _GT_DIR_NAMES:
        candidate = parent / name
        if candidate.is_dir():
            logger.info("Auto-discovered GT directory: %s", candidate)
            return str(candidate)

    return None


def _find_prediction_hdf5(outputs: dict[str, Any]) -> str | None:
    """从执行输出中定位预测概率图 HDF5 文件。

    outputs 值可能是 .h5 文件（显式路径）或输出目录（adapter 默认契约）；
    目录时按 *_pred.h5 → *.h5 优先级递归搜索（与 wrapper 命名约定一致）。
    """
    for key in _PRED_OUTPUT_KEYS:
        value = outputs.get(key)
        if not isinstance(value, str):
            continue
        p = Path(value)
        if p.is_file() and value.lower().endswith((".h5", ".hdf5")):
            return value
        if p.is_dir():
            for pattern in ("*_pred.h5", "*_pred.hdf5", "*.h5", "*.hdf5"):
                matches = sorted(p.rglob(pattern))
                if matches:
                    return str(matches[0])
    return None


def _has_real_prediction_output(outputs: dict[str, Any]) -> bool:
    """判断是否产出了真实预测产物（存在的文件或非空目录）。

    用于区分“nnUNet NIfTI 等无法审计但真实的预测”与“无输出/假路径”，
    避免后者误触发人工复核。
    """
    for value in outputs.values():
        if isinstance(value, str) and value:
            p = Path(value)
            if p.is_file():
                return True
            if p.is_dir() and any(p.iterdir()):
                return True
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item and Path(item).is_file():
                    return True
    return False


def _find_resolution_key(node: Any) -> list[Any] | None:
    """递归查找 YAML 配置中的 resolution 键（train/test 段嵌套）。"""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "resolution" and isinstance(value, list):
                return value
            found = _find_resolution_key(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_resolution_key(item)
            if found is not None:
                return found
    return None


def _resolve_resolution(state: AgentState) -> tuple[float, float, float] | None:
    """解析体素物理尺寸：state 显式指定 > 数据集 YAML 配置（configs/lucchi_pp.yaml）。"""
    res = state.get("resolution")
    if res:
        return (float(res[0]), float(res[1]), float(res[2]))

    config_path = resolve_config_file("lucchi_pp.yaml")
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        logger.debug("Failed to load dataset config for resolution: %s", e)
        return None
    found = _find_resolution_key(cfg)
    if found and len(found) == 3:
        logger.info("Loaded resolution from %s: %s", config_path, found)
        return (float(found[0]), float(found[1]), float(found[2]))
    return None


def _merge_audit(result_dict: dict[str, Any], audit_info: dict[str, Any]) -> dict[str, Any]:
    """将结构审计结果合并进 eval_result。

    升级规则：LLM verdict 非 usable 或 LLM 不可用时 → needs_review=True；
    usable 且高置信时不改变 adapter 原有判断（只升不降）。
    """
    decision = audit_info.get("llm_decision", {})
    verdict = str(decision.get("verdict", "unknown"))
    confidence = coerce_float(decision.get("confidence", 0.0))
    reasoning = str(decision.get("reasoning", ""))

    # 程序化指标增补到 metrics
    programmatic = audit_info.get("programmatic", {})
    metrics = dict(result_dict.get("metrics", {}))
    connectivity = programmatic.get("connectivity", {})
    if "count" in connectivity:
        metrics["mito_count"] = connectivity["count"]
    uncertainty = programmatic.get("uncertainty", {})
    if "low_confidence_ratio" in uncertainty:
        metrics["low_confidence_ratio"] = uncertainty["low_confidence_ratio"]
    topology = programmatic.get("topology", {})
    if "mean_genus" in topology:
        metrics["mean_genus"] = topology["mean_genus"]
    result_dict["metrics"] = metrics

    llm_ok = bool(decision.get("llm_available", False))
    if llm_ok:
        # LLM 可用：usable 且高置信时维持 adapter 原判断（只升不降），否则升级
        if not (verdict == "usable" and confidence >= 0.7):
            result_dict["needs_review"] = True
    else:
        # LLM 不可用：仅程序化指标异常时升级
        # （避免无 LLM 环境下每次无 GT 运行都强制阻断人工复核）
        low_conf = coerce_float(uncertainty.get("low_confidence_ratio", 0.0))
        programmatic_anomaly = bool(topology.get("topology_anomaly", False)) or low_conf > 0.15
        if programmatic_anomaly:
            result_dict["needs_review"] = True

    summary = result_dict.get("summary", "")
    audit_summary = f"LLM audit: {verdict} ({confidence:.2f}) {reasoning}".strip()
    result_dict["summary"] = f"{summary} | {audit_summary}" if summary else audit_summary
    result_dict["structure_audit"] = audit_info
    return result_dict


def evaluator_node(state: AgentState) -> dict[str, Any]:
    """评估器 Node：调用 adapter.evaluate() 进行程序化质量评估。"""
    logger.info("entering evaluator_node")

    tool_group = state.get("selected_tool_group", "")
    if not tool_group or tool_group == "none":
        logger.warning("No tool group selected, skipping evaluation")
        return {"eval_result": {"needs_review": False, "summary": "No tool group, skip evaluation"}}

    # 获取最后一步执行结果的 outputs
    steps = state.get("execution_steps", [])
    if not steps:
        logger.warning("No execution steps, skipping evaluation")
        return {"eval_result": {"needs_review": False, "summary": "No execution steps"}}

    last_step = steps[-1]
    outputs = last_step.outputs

    # dry-run 模式：跳过实际评估
    if state.get("dry_run", False):
        logger.info("DRY-RUN: skipping evaluation")
        return {"eval_result": {"needs_review": False, "summary": "[dry-run] evaluation skipped"}}

    # 获取 adapter 并调用 evaluate()
    try:
        adapter = get_adapter(tool_group)
    except ValueError as e:
        logger.error("Failed to get adapter for evaluation: %s", e)
        return {"eval_result": {"needs_review": True, "summary": f"Adapter error: {e}"}}

    # 从 state 解析 GT 路径（显式指定 > 自动发现 > None）
    gt_path = _resolve_gt_path(state)

    eval_result = adapter.evaluate(outputs, gt_path=gt_path)
    logger.info(
        "Evaluation: needs_review=%s, summary=%s",
        eval_result.needs_review,
        eval_result.summary,
    )

    result_dict = asdict(eval_result)

    # GT 不可用时：结构审计 + LLM 综合判断（三层决策模型的中间层）
    if gt_path is None:
        pred_path = _find_prediction_hdf5(outputs)
        if pred_path:
            logger.info("No GT available, running structure audit on %s", pred_path)
            audit_info = audit_prediction(pred_path, resolution=_resolve_resolution(state))
            result_dict = _merge_audit(result_dict, audit_info)
            logger.info(
                "LLM audit: verdict=%s, needs_review=%s",
                audit_info.get("llm_decision", {}).get("verdict"),
                result_dict["needs_review"],
            )
        elif _has_real_prediction_output(outputs):
            # 无 GT 且预测无法自动审计（如 nnUNet NIfTI 输出）→ 交人工决策。
            # 真实无 GT 场景的微调触发入口：系统无法判断好坏时应当问人。
            result_dict["needs_review"] = True
            existing = result_dict.get("summary", "")
            note = "无 GT 且预测无法自动审计，请人工决策（可选择微调）"
            result_dict["summary"] = f"{existing} | {note}" if existing else note
            logger.info("No GT + non-auditable prediction; flagging needs_review")
        else:
            logger.info(
                "No prediction HDF5 found in outputs (keys=%s), skipping structure audit",
                sorted(outputs),
            )

    return {"eval_result": result_dict}


def route_after_evaluation(state: AgentState) -> str:
    """路由条件：evaluator 之后的条件边。"""
    eval_result = state.get("eval_result", {})
    if not eval_result.get("needs_review", False):
        return "presenter"  # 自动通过
    return "human_review"  # 需要用户确认
