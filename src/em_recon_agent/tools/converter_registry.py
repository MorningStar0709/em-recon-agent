"""转换路由注册表：from→to 映射 + ETA 估算 + 多跳路径搜索。"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ConverterEntry:
    """单个转换规则。"""

    from_format: str
    to_format: str
    script: str
    env: str = "uv"
    eta_seconds_per_gb: float = 60.0

    def estimate_eta(self, file_size_gb: float) -> float:
        """估算转换耗时（秒）。"""
        return self.eta_seconds_per_gb * file_size_gb


class ConverterRegistry:
    """转换路由注册表，支持单跳查找和多跳路径搜索（BFS）。"""

    def __init__(self, converters: list[ConverterEntry] | None = None) -> None:
        self._converters = converters or []

    @classmethod
    def load(cls, yaml_path: str | Path) -> ConverterRegistry:
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Converter config not found: {path}")

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        entries: list[ConverterEntry] = []
        for item in data.get("converters", []):
            entries.append(
                ConverterEntry(
                    from_format=item["from"],
                    to_format=item["to"],
                    script=item["script"],
                    env=item.get("env", "uv"),
                    eta_seconds_per_gb=item.get("eta_seconds_per_gb", 60.0),
                )
            )

        logger.info("Loaded %d converters from %s", len(entries), path)
        return cls(entries)

    @property
    def converters(self) -> list[ConverterEntry]:
        return list(self._converters)

    def find(self, from_format: str, to_format: str) -> ConverterEntry | None:
        """查找 from→to 的单跳转换规则。"""
        for entry in self._converters:
            if entry.from_format == from_format and entry.to_format == to_format:
                return entry
        return None

    def find_path(
        self,
        from_format: str,
        to_format: str,
        max_hops: int = 3,
    ) -> list[ConverterEntry] | None:
        """BFS 搜索 from→to 的转换路径（支持多跳）。

        Args:
            from_format: 源格式。
            to_format: 目标格式。
            max_hops: 最大跳数（默认 3，避免过长链路）。

        Returns:
            转换步骤列表（按顺序执行），或 None（不可达）。
        """
        if from_format == to_format:
            return []

        # 构建邻接表: format → list[ConverterEntry]
        adjacency: dict[str, list[ConverterEntry]] = {}
        for entry in self._converters:
            adjacency.setdefault(entry.from_format, []).append(entry)

        # BFS: (当前格式, 路径)
        queue: deque[tuple[str, list[ConverterEntry]]] = deque()
        queue.append((from_format, []))
        visited: set[str] = {from_format}

        while queue:
            current, path = queue.popleft()
            if len(path) >= max_hops:
                continue

            for entry in adjacency.get(current, []):
                new_path = [*path, entry]
                if entry.to_format == to_format:
                    logger.info(
                        "Found conversion path: %s",
                        " → ".join(
                            [from_format] + [e.to_format for e in new_path]
                        ),
                    )
                    return new_path

                if entry.to_format not in visited:
                    visited.add(entry.to_format)
                    queue.append((entry.to_format, new_path))

        logger.warning(
            "No conversion path from '%s' to '%s' (max_hops=%d)",
            from_format,
            to_format,
            max_hops,
        )
        return None
