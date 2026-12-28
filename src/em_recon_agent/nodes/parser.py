"""解析器 Node：自然语言 → 结构化任务。

MVP 阶段使用关键词匹配规则解析，不依赖 LLM。

支持的关键词:
  结构: 线粒体(mitochondria), 神经元(neuron), 突触(synapse)
  任务: 重建(reconstruction), 统计(quantification), 分割(segmentation)
  标注: 训练集/标注(has_labels=True)
"""

from __future__ import annotations

import logging
import re

from em_recon_agent.state import AgentState, ParsedTask

logger = logging.getLogger(__name__)

# 关键词 → 结构映射
_STRUCTURE_KEYWORDS: dict[str, list[str]] = {
    "mitochondria": ["线粒体", "mitochondria", "mito"],
    "neuron": ["神经元", "neuron", "神经细胞", "神经"],
    "synapse": ["突触", "synapse", "突触连接"],
    "membrane": ["细胞膜", "膜结构", "membrane"],
}

# 关键词 → 任务映射（各任务关键词互斥，避免匹配歧义）
_TASK_KEYWORDS: dict[str, list[str]] = {
    "reconstruction": ["重建", "reconstruction", "recon", "追踪", "tracing"],
    "quantification": [
        "统计", "quantification", "计数", "数量", "分析",
        "多少", "几个", "计算", "测量", "count", "measure",
        "体积", "面积", "长度", "大小", "密度",
    ],
    "segmentation": ["分割", "segmentation", "标注", "labeling", "识别", "检测", "detect"],
}

# 标注关键词
_LABEL_KEYWORDS = ["训练集", "训练数据", "训练", "标注", "labeled", "training", "有标签"]

# 工具关键词
_TOOL_KEYWORDS: dict[str, list[str]] = {
    "nnunet": ["nnunet", "nnu-net", "nnu net"],
    "pytc": ["pytc", "pytorch connectomics", "connectomics"],
    "segneuron": ["segneuron", "seg-neuron"],
    "sam": ["sam", "segment anything"],
    "mitonet": ["mitonet", "mito-net"],
}


def _match_structure(query: str) -> str:
    """从查询中匹配结构类型。"""
    query_lower = query.lower()
    for structure, keywords in _STRUCTURE_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                return structure
    return "unknown"


def _match_task(query: str) -> str:
    """从查询中匹配任务类型。"""
    query_lower = query.lower()
    for task, keywords in _TASK_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                return task
    return "unknown"


def _match_labels(query: str) -> bool | None:
    """检测是否提及训练标注。"""
    query_lower = query.lower()
    for kw in _LABEL_KEYWORDS:
        if kw in query_lower:
            return True
    return None


def _find_unresolved(query: str) -> list[str]:
    """提取无法识别的关键词。

    MVP stub — 始终返回空列表，待后续实现关键词提取逻辑。
    """
    return []


def _match_tool_hint(query: str) -> str | None:
    """检测查询中是否包含工具偏好关键词。

    短关键词（≤4 字符）使用单词边界匹配，避免 "sam" 匹配 "same"/"sample"。
    使用 re.ASCII 确保中文上下文不影响边界判断。
    """
    query_lower = query.lower()
    for tool, keywords in _TOOL_KEYWORDS.items():
        for kw in keywords:
            if len(kw) <= 4 and kw.isascii():
                if re.search(rf"\b{re.escape(kw)}\b", query_lower, re.ASCII):
                    return tool
            elif kw in query_lower:
                return tool
    return None


def parse_query(query: str) -> ParsedTask:
    """将自然语言查询解析为结构化任务描述。

    Args:
        query: 用户输入的自然语言查询。

    Returns:
        ParsedTask 结构化任务描述。
    """
    structure = _match_structure(query)
    task = _match_task(query)
    has_labels = _match_labels(query)
    unresolved = _find_unresolved(query)
    tool_hint = _match_tool_hint(query)

    return ParsedTask(
        structure=structure,
        task=task,
        has_labels=has_labels,
        unresolved=unresolved,
        tool_hint=tool_hint,
    )


def parser_node(state: AgentState) -> dict:
    """解析器 Node：将用户输入解析为结构化任务。"""
    logger.info("entering parser_node")

    query = state.get("user_query", "")
    if not query:
        logger.warning("Empty user_query, returning empty ParsedTask")
        return {"parsed_task": ParsedTask(structure="unknown", task="unknown")}

    parsed_task = parse_query(query)
    logger.info(
        "Parsed: structure=%s, task=%s, has_labels=%s",
        parsed_task.structure,
        parsed_task.task,
        parsed_task.has_labels,
    )

    return {"parsed_task": parsed_task}
