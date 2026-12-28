"""Presenter Node：结果呈现（按任务类型分发格式化器）。

泛化自原 Postprocess Node，支持多种任务类型的结果呈现：
- quantification: 表格 + 统计
- segmentation: 输出路径 + 切片元数据
- reconstruction: 体积渲染元数据
- generic: 通用输出
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from em_recon_agent.state import AgentState

logger = logging.getLogger(__name__)


def _find_prediction_file(state: AgentState) -> Path | None:
    """从执行步骤中查找预测产物 HDF5 文件或目录。"""
    steps = state.get("execution_steps", [])
    for step in reversed(steps):
        # 检查 output_path（可能是目录，包含多个 *_pred.h5）
        output_path = step.outputs.get("output_path", "")
        if output_path:
            p = Path(output_path)
            if p.is_dir() and list(p.glob("*_pred.h5")):
                return p
            if p.is_file() and p.suffix == ".h5":
                return p

        output_files = step.outputs.get("output_files", [])
        for f in output_files:
            if f.endswith(".h5") and "prediction" in f.lower():
                p = Path(f)
                if p.is_file():
                    return p
        # 也检查 output_folder（nnUNet）
        folder = step.outputs.get("output_folder")
        if folder:
            nii_files = list(Path(folder).glob("*.nii.gz"))
            if nii_files:
                return nii_files[0]
    return None


def _present_quantification(state: AgentState) -> dict[str, Any]:
    """量化任务结果呈现：计数线粒体（连通分量分析）。"""
    # 验证是否通过
    verification = state.get("verification")
    if verification and verification.status != "pass":
        logger.warning("Verification not passed, skipping quantification")
        return {}

    # 查找预测产物
    pred_file = _find_prediction_file(state)
    if pred_file is None:
        logger.warning("No prediction file found, skipping quantification")
        return {"quantification_result": {"error": "No prediction file found", "count": 0}}

    logger.info("Running quantification on: %s", pred_file)

    try:
        if pred_file.is_dir():
            # 批量计数（目录中包含多个 *_pred.h5）
            from em_recon_agent.scripts.count_mitochondria_batch import count_batch

            result = count_batch(pred_file)
            logger.info(
                "Batch quantification: %d volumes, %d total mitochondria",
                result.get("total_volumes", 0),
                result.get("total_mitochondria", 0),
            )
        else:
            # 单文件计数
            from em_recon_agent.scripts.count_mitochondria import count_mitochondria

            result = count_mitochondria(pred_file)
            logger.info("Quantification result: %d mitochondria", result.get("count", 0))

        return {"quantification_result": result}

    except Exception as e:
        logger.error("Quantification failed: %s", e)
        return {"quantification_result": {"error": str(e), "count": 0}}


def _present_segmentation(state: AgentState) -> dict[str, Any]:
    """分割任务结果呈现：输出路径 + 切片元数据。"""
    steps = state.get("execution_steps", [])
    if not steps:
        return {}

    last_step = steps[-1]
    outputs = last_step.outputs

    return {
        "presentation": {
            "type": "segmentation",
            "output_path": outputs.get("output_path", ""),
            "output_files": outputs.get("output_files", []),
        }
    }


def _present_reconstruction(state: AgentState) -> dict[str, Any]:
    """重建任务结果呈现：体积渲染元数据。"""
    steps = state.get("execution_steps", [])
    if not steps:
        return {}

    last_step = steps[-1]
    outputs = last_step.outputs

    return {
        "presentation": {
            "type": "reconstruction",
            "output_path": outputs.get("output_path", ""),
            "volume_shape": outputs.get("volume_shape"),
        }
    }


def _present_generic(state: AgentState) -> dict[str, Any]:
    """通用结果呈现。"""
    return {}


def presenter_node(state: AgentState) -> dict[str, Any]:
    """呈现器 Node：根据任务类型执行相应结果呈现，并合并历史经验区块。

    支持:
        - quantification: 计数线粒体（连通分量分析）
        - segmentation: 输出路径 + 元数据
        - reconstruction: 体积渲染元数据
        - 其他任务: 跳过

    记忆闭环：若 state 带 memory_recall 且 block 非空，合并中性参谋经验区块。
    """
    logger.info("entering presenter_node")

    parsed_task = state.get("parsed_task")
    task = getattr(parsed_task, "task", None) if parsed_task else None

    if task == "quantification":
        result = _present_quantification(state)
    elif task == "segmentation":
        result = _present_segmentation(state)
    elif task == "reconstruction":
        result = _present_reconstruction(state)
    else:
        logger.info("Task '%s' uses generic presentation", task)
        result = _present_generic(state)

    return _merge_memory_experience(state, result)


def _merge_memory_experience(state: AgentState, result: dict[str, Any]) -> dict[str, Any]:
    """合并中性参谋历史经验区块（memory_recall.block 非空时才呈现）"""
    recalled = state.get("memory_recall")
    if recalled and recalled.get("block"):
        result["memory_experience"] = recalled["block"]
    return result


# 向后兼容别名
postprocess_node = presenter_node
