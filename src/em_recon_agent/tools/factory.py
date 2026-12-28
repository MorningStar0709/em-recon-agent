"""工具适配器工厂：根据工具组名称创建适配器实例。"""

from __future__ import annotations

import logging
import os
from typing import Any

from em_recon_agent.defaults import get_conda_env, get_project_path
from em_recon_agent.tools.base import ToolAdapter
from em_recon_agent.tools.mitonet_adapter import MitoNetAdapter
from em_recon_agent.tools.nnunet_adapter import NnUNetAdapter
from em_recon_agent.tools.pytc_adapter import PyTCAdapter
from em_recon_agent.tools.sam_adapter import SAMAdapter
from em_recon_agent.tools.segneuron_adapter import SegNeuronAdapter

logger = logging.getLogger(__name__)

# 项目根目录相对路径（用于 repo_path_default）
_PROJECT = str(get_project_path(""))
_DEFAULT_CONDA_ENV = get_conda_env()

# 工具组名称 → 适配器类 + 配置
_ADAPTER_CONFIGS: dict[str, dict[str, Any]] = {
    "pytc_mito": {
        "adapter_class": PyTCAdapter,
        "repo_path_env": "PYTC_REPO_PATH",
        "repo_path_default": f"{_PROJECT}/third_party/pytorch_connectomics",
        "conda_env": _DEFAULT_CONDA_ENV,
    },
    "nnunet_mito": {
        "adapter_class": NnUNetAdapter,
        "repo_path_env": "NNUNET_DATA_ROOT",
        "repo_path_default": f"{_PROJECT}/data/nnunet_lucchi_pp",
        "conda_env": _DEFAULT_CONDA_ENV,
    },
    "segneuron_neuron": {
        "adapter_class": SegNeuronAdapter,
        "repo_path_env": "SEGNEURON_PATH",
        "repo_path_default": _PROJECT,
        "conda_env": _DEFAULT_CONDA_ENV,
    },
    "sam_general": {
        "adapter_class": SAMAdapter,
        "repo_path_env": "SAM_PATH",
        "repo_path_default": _PROJECT,
        "conda_env": _DEFAULT_CONDA_ENV,
    },
    "mitonet_mito": {
        "adapter_class": MitoNetAdapter,
        "repo_path_env": "MITONET_PATH",
        "repo_path_default": _PROJECT,
        "conda_env": _DEFAULT_CONDA_ENV,
    },
}


def get_adapter(tool_group: str) -> ToolAdapter:
    """根据工具组名称获取对应的适配器实例。

    Args:
        tool_group: 工具组名称（如 "pytc_mito"）。

    Returns:
        ToolAdapter 实例。

    Raises:
        ValueError: 未知的工具组名称。
    """
    config = _ADAPTER_CONFIGS.get(tool_group)
    if config is None:
        raise ValueError(
            f"Unknown tool group: '{tool_group}'. Available: {list(_ADAPTER_CONFIGS.keys())}"
        )

    adapter_class: type[ToolAdapter] = config["adapter_class"]
    repo_path = os.environ.get(config["repo_path_env"], config["repo_path_default"])

    return adapter_class(
        repo_path=repo_path,
        conda_env=config.get("conda_env", _DEFAULT_CONDA_ENV),
    )
