"""工具分组注册表 + 预筛逻辑。

从 YAML 加载工具分组定义，根据 ParsedTask 规则预筛候选工具组。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from em_recon_agent.state import ParsedTask

logger = logging.getLogger(__name__)


@dataclass
class ToolGroup:
    """工具分组定义。"""

    name: str
    description: str
    target_structure: str
    requires_training_data: bool
    tools: list[str] = field(default_factory=list)
    env_name: str = ""


class ToolGroupRegistry:
    """工具分组注册表。"""

    def __init__(self, groups: list[ToolGroup] | None = None) -> None:
        self._groups = groups or []

    @classmethod
    def load(cls, yaml_path: str | Path) -> ToolGroupRegistry:
        """从 YAML 文件加载工具分组。

        Args:
            yaml_path: YAML 配置文件路径。

        Returns:
            ToolGroupRegistry 实例。
        """
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Tool groups config not found: {path}")

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        groups = []
        for group_data in data.get("groups", []):
            groups.append(
                ToolGroup(
                    name=group_data["name"],
                    description=group_data.get("description", ""),
                    target_structure=group_data.get("target_structure", ""),
                    requires_training_data=group_data.get("requires_training_data", False),
                    tools=group_data.get("tools", []),
                    env_name=group_data.get("env_name", ""),
                )
            )

        logger.info("Loaded %d tool groups from %s", len(groups), path)
        return cls(groups)

    @property
    def groups(self) -> list[ToolGroup]:
        """所有已注册的工具分组。"""
        return list(self._groups)

    def get(self, name: str) -> ToolGroup | None:
        """按名称查找工具分组。"""
        for group in self._groups:
            if group.name == name:
                return group
        return None

    def filter(self, parsed_task: ParsedTask) -> list[ToolGroup]:
        """根据解析任务规则预筛候选工具组。

        规则:
            1. structure 匹配（target_structure == parsed_task.structure）
            2. 标注过滤:
               - has_labels=True → 包含需要训练的组
               - has_labels=False（明确无标注）→ 排除需要训练的组
               - has_labels=None（未提及）→ 不排除

        Args:
            parsed_task: 解析后的任务描述。

        Returns:
            候选工具组列表。
        """
        candidates = []
        for group in self._groups:
            # 规则 1: 结构匹配（"*" 通配符匹配任意已知结构，不匹配 "unknown"）
            if group.target_structure == "*":
                if parsed_task.structure == "unknown":
                    continue
            elif group.target_structure != parsed_task.structure:
                continue

            # 规则 2: 标注过滤（仅 has_labels=False 明确排除）
            if parsed_task.has_labels is False and group.requires_training_data:
                continue

            candidates.append(group)

        logger.info(
            "Filtered %d candidates for task(structure=%s, has_labels=%s)",
            len(candidates),
            parsed_task.structure,
            parsed_task.has_labels,
        )
        return candidates
