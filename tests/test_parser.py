"""解析器 Node 单元测试。"""

from __future__ import annotations

from em_recon_agent.nodes.parser import (
    _match_labels,
    _match_structure,
    _match_task,
    parse_query,
    parser_node,
)
from em_recon_agent.state import ParsedTask

# ── parse_query() 测试 ──────────────────────────────────────────────────


class TestParseQuery:
    """测试 parse_query 函数。"""

    def test_mito_reconstruction(self) -> None:
        """'帮我重建线粒体' → mitochondria + reconstruction。"""
        result = parse_query("帮我重建线粒体")
        assert result.structure == "mitochondria"
        assert result.task == "reconstruction"
        assert result.has_labels is None

    def test_mito_with_labels(self) -> None:
        """'根据训练集重建线粒体' → mitochondria + reconstruction + has_labels=True。"""
        result = parse_query("根据训练集重建线粒体")
        assert result.structure == "mitochondria"
        assert result.task == "reconstruction"
        assert result.has_labels is True

    def test_mito_quantification(self) -> None:
        """'统计线粒体个数' → mitochondria + quantification。"""
        result = parse_query("统计线粒体个数")
        assert result.structure == "mitochondria"
        assert result.task == "quantification"
        assert result.has_labels is None

    def test_mito_quantification_how_many(self) -> None:
        """'这个体块中有多少线粒体' → mitochondria + quantification。"""
        result = parse_query("这个体块中有多少线粒体")
        assert result.structure == "mitochondria"
        assert result.task == "quantification"

    def test_mito_quantification_count(self) -> None:
        """'count mitochondria' → mitochondria + quantification。"""
        result = parse_query("count mitochondria")
        assert result.structure == "mitochondria"
        assert result.task == "quantification"

    def test_mito_quantification_measure(self) -> None:
        """'测量线粒体体积' → mitochondria + quantification。"""
        result = parse_query("测量线粒体体积")
        assert result.structure == "mitochondria"
        assert result.task == "quantification"

    def test_neuron_tracing(self) -> None:
        """'追踪神经元' → neuron + reconstruction。"""
        result = parse_query("追踪神经元")
        assert result.structure == "neuron"
        assert result.task == "reconstruction"

    def test_mito_detect(self) -> None:
        """'检测线粒体' → mitochondria + segmentation。"""
        result = parse_query("检测线粒体")
        assert result.structure == "mitochondria"
        assert result.task == "segmentation"

    def test_neuron_reconstruction(self) -> None:
        """'重建神经元' → neuron + reconstruction。"""
        result = parse_query("重建神经元")
        assert result.structure == "neuron"
        assert result.task == "reconstruction"
        assert result.has_labels is None

    def test_synapse_segmentation(self) -> None:
        """'分割突触' → synapse + segmentation。"""
        result = parse_query("分割突触")
        assert result.structure == "synapse"
        assert result.task == "segmentation"

    def test_english_input(self) -> None:
        """'reconstruct mitochondria' → mitochondria + reconstruction。"""
        result = parse_query("reconstruct mitochondria")
        assert result.structure == "mitochondria"
        assert result.task == "reconstruction"

    def test_unknown_structure(self) -> None:
        """无法识别的结构 → unknown。"""
        result = parse_query("帮我分析这个数据")
        assert result.structure == "unknown"

    def test_unknown_task(self) -> None:
        """无法识别的任务 → unknown。"""
        result = parse_query("线粒体")
        assert result.structure == "mitochondria"
        assert result.task == "unknown"

    def test_tool_hint_nnunet(self) -> None:
        """查询含 'nnUNet' → tool_hint='nnunet'"""
        result = parse_query("用nnUNet重建线粒体")
        assert result.tool_hint == "nnunet"

    def test_tool_hint_pytc(self) -> None:
        """查询含 'pytc' → tool_hint='pytc'"""
        result = parse_query("用pytc重建线粒体")
        assert result.tool_hint == "pytc"

    def test_tool_hint_none(self) -> None:
        """无工具关键词 → tool_hint=None"""
        result = parse_query("重建线粒体")
        assert result.tool_hint is None

    def test_tool_hint_segneuron(self) -> None:
        """查询含 'SegNeuron' → tool_hint='segneuron'"""
        result = parse_query("用SegNeuron分割神经元")
        assert result.tool_hint == "segneuron"

    def test_tool_hint_sam(self) -> None:
        """查询含 'SAM' → tool_hint='sam'"""
        result = parse_query("用SAM分割")
        assert result.tool_hint == "sam"

    def test_tool_hint_sam_no_false_positive(self) -> None:
        """'same'/'sample' 不应触发 tool_hint='sam'"""
        result = parse_query("use the same settings to segment mitochondria")
        assert result.tool_hint is None

        result2 = parse_query("segment the sample volume")
        assert result2.tool_hint is None

    def test_tool_hint_mitonet(self) -> None:
        """查询含 'MitoNet' → tool_hint='mitonet'"""
        result = parse_query("用MitoNet重建线粒体")
        assert result.tool_hint == "mitonet"

    def test_membrane_structure(self) -> None:
        """'分割细胞膜' → membrane + segmentation"""
        result = parse_query("分割细胞膜")
        assert result.structure == "membrane"
        assert result.task == "segmentation"


# ── 辅助函数测试 ────────────────────────────────────────────────────────


class TestMatchFunctions:
    """测试关键词匹配辅助函数。"""

    def test_match_structure_mito(self) -> None:
        assert _match_structure("线粒体数据") == "mitochondria"

    def test_match_structure_neuron(self) -> None:
        assert _match_structure("神经元重建") == "neuron"

    def test_match_structure_unknown(self) -> None:
        assert _match_structure("未知结构") == "unknown"

    def test_match_task_reconstruction(self) -> None:
        assert _match_task("重建任务") == "reconstruction"

    def test_match_task_quantification(self) -> None:
        assert _match_task("统计分析") == "quantification"

    def test_match_task_unknown(self) -> None:
        assert _match_task("未知任务") == "unknown"

    def test_match_labels_positive(self) -> None:
        assert _match_labels("使用训练集") is True

    def test_match_labels_negative(self) -> None:
        assert _match_labels("普通查询") is None


# ── parser_node() 测试 ──────────────────────────────────────────────────


class TestParserNode:
    """测试 parser_node 函数。"""

    def test_node_returns_parsed_task(self) -> None:
        """Node 应返回包含 parsed_task 的 dict。"""
        state = {"user_query": "重建线粒体", "data_path": "/test", "messages": []}
        result = parser_node(state)
        assert "parsed_task" in result
        assert isinstance(result["parsed_task"], ParsedTask)
        assert result["parsed_task"].structure == "mitochondria"

    def test_node_empty_query(self) -> None:
        """空查询应返回 unknown。"""
        state = {"user_query": "", "data_path": "/test", "messages": []}
        result = parser_node(state)
        assert result["parsed_task"].structure == "unknown"
        assert result["parsed_task"].task == "unknown"
