"""工具分组注册表单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from em_recon_agent.state import ParsedTask
from em_recon_agent.tool_groups.registry import ToolGroup, ToolGroupRegistry


@pytest.fixture
def sample_config(tmp_path: Path) -> Path:
    """创建示例工具分组配置文件。"""
    config = {
        "groups": [
            {
                "name": "pytc_mito",
                "description": "PyTC 线粒体推理",
                "target_structure": "mitochondria",
                "requires_training_data": False,
                "tools": ["pytc_predict", "pytc_decode"],
                "env_name": "pytc",
            },
            {
                "name": "nnunet_mito",
                "description": "nnUNet 线粒体训练",
                "target_structure": "mitochondria",
                "requires_training_data": True,
                "tools": ["nnunet_train", "nnunet_predict"],
                "env_name": "nnunet",
            },
        ]
    }
    config_path = tmp_path / "tool_groups.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f)
    return config_path


@pytest.fixture
def registry(sample_config: Path) -> ToolGroupRegistry:
    """加载示例配置的注册表。"""
    return ToolGroupRegistry.load(sample_config)


# ── ToolGroupRegistry.load() 测试 ──────────────────────────────────────


class TestLoad:
    """测试 YAML 加载。"""

    def test_load_groups(self, registry: ToolGroupRegistry) -> None:
        assert len(registry.groups) == 2

    def test_load_group_fields(self, registry: ToolGroupRegistry) -> None:
        group = registry.get("pytc_mito")
        assert group is not None
        assert group.target_structure == "mitochondria"
        assert group.requires_training_data is False
        assert "pytc_predict" in group.tools

    def test_load_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            ToolGroupRegistry.load("/nonexistent/path.yaml")


# ── ToolGroupRegistry.get() 测试 ───────────────────────────────────────


class TestGet:
    """测试按名称查找。"""

    def test_get_existing(self, registry: ToolGroupRegistry) -> None:
        group = registry.get("pytc_mito")
        assert group is not None
        assert group.name == "pytc_mito"

    def test_get_nonexistent(self, registry: ToolGroupRegistry) -> None:
        assert registry.get("nonexistent") is None


# ── ToolGroupRegistry.filter() 测试 ────────────────────────────────────


class TestFilter:
    """测试规则预筛。"""

    def test_filter_mito_no_labels(self, registry: ToolGroupRegistry) -> None:
        """has_labels=None（未提及）→ 不排除需要训练的组。"""
        task = ParsedTask(structure="mitochondria", task="reconstruction")
        candidates = registry.filter(task)
        # has_labels=None 不再排除 requires_training_data=True 的组
        assert len(candidates) == 2
        names = {c.name for c in candidates}
        assert "pytc_mito" in names
        assert "nnunet_mito" in names

    def test_filter_mito_explicit_no_labels(self, registry: ToolGroupRegistry) -> None:
        """has_labels=False（明确无标注）→ 排除需要训练的组。"""
        task = ParsedTask(structure="mitochondria", task="reconstruction", has_labels=False)
        candidates = registry.filter(task)
        assert len(candidates) == 1
        assert candidates[0].name == "pytc_mito"

    def test_filter_mito_with_labels(self, registry: ToolGroupRegistry) -> None:
        """有标注 → 返回所有匹配的组（包括需要训练的）。"""
        task = ParsedTask(structure="mitochondria", task="reconstruction", has_labels=True)
        candidates = registry.filter(task)
        assert len(candidates) == 2
        names = {c.name for c in candidates}
        assert "pytc_mito" in names
        assert "nnunet_mito" in names

    def test_filter_neuron_no_match(self, registry: ToolGroupRegistry) -> None:
        """无匹配结构 → 空列表。"""
        task = ParsedTask(structure="neuron", task="reconstruction")
        candidates = registry.filter(task)
        assert len(candidates) == 0

    def test_filter_unknown_structure(self, registry: ToolGroupRegistry) -> None:
        """unknown 结构 → 空列表。"""
        task = ParsedTask(structure="unknown", task="unknown")
        candidates = registry.filter(task)
        assert len(candidates) == 0

    def test_filter_wildcard_matches_any_structure(self) -> None:
        """通配符 target_structure='*' 应匹配任意已知结构，不匹配 unknown。"""
        groups = [
            ToolGroup("sam_general", "", "*", False),
            ToolGroup("pytc_mito", "", "mitochondria", False),
        ]
        reg = ToolGroupRegistry(groups)

        # unknown 结构不匹配通配符
        task = ParsedTask(structure="unknown", task="segmentation")
        candidates = reg.filter(task)
        assert len(candidates) == 0

        # mitochondria 结构匹配两个
        task2 = ParsedTask(structure="mitochondria", task="reconstruction")
        candidates2 = reg.filter(task2)
        assert len(candidates2) == 2

        # neuron 结构只匹配通配符
        task3 = ParsedTask(structure="neuron", task="segmentation")
        candidates3 = reg.filter(task3)
        assert len(candidates3) == 1
        assert candidates3[0].name == "sam_general"

    def test_filter_wildcard_with_labels_filter(self) -> None:
        """通配符组也受 has_labels 过滤。"""
        groups = [
            ToolGroup("sam_general", "", "*", False),
            ToolGroup("segneuron_neuron", "", "neuron", True),
        ]
        reg = ToolGroupRegistry(groups)

        # has_labels=False 排除需要训练的组
        task = ParsedTask(structure="neuron", task="segmentation", has_labels=False)
        candidates = reg.filter(task)
        assert len(candidates) == 1
        assert candidates[0].name == "sam_general"


# ── ToolGroup dataclass 测试 ───────────────────────────────────────────


class TestToolGroup:
    """测试 ToolGroup 数据类。"""

    def test_creation(self) -> None:
        group = ToolGroup(
            name="test",
            description="test group",
            target_structure="mitochondria",
            requires_training_data=False,
            tools=["tool1", "tool2"],
            env_name="test_env",
        )
        assert group.name == "test"
        assert len(group.tools) == 2

    def test_defaults(self) -> None:
        group = ToolGroup(
            name="test",
            description="",
            target_structure="",
            requires_training_data=False,
        )
        assert group.tools == []
        assert group.env_name == ""
