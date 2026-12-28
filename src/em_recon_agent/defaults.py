"""项目级默认配置常量。

所有硬编码路径/配置集中管理，便于跨环境迁移。
conda 路径从 .env 文件读取，不依赖系统环境变量。
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# 项目根目录（em-recon-agent/）
PROJECT_ROOT = Path(__file__).parent.parent.parent

# 加载当前工作目录的 .env 文件（如存在）
try:
    from dotenv import load_dotenv

    _env_path = Path.cwd() / ".env"
    if _env_path.is_file():
        load_dotenv(_env_path)
except ImportError:
    pass


def get_config_dir() -> Path:
    """Return the preferred runtime configuration directory.

    Installed wheels keep configurations inside ``em_recon_agent/configs``.
    An explicit environment override is useful for site-specific deployments.
    """
    configured = os.environ.get("EM_RECON_CONFIG_DIR")
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parent / "configs"


def resolve_config_file(filename: str) -> Path:
    """Resolve a configuration file from an override, the package, or the source tree."""
    package_dir = Path(__file__).resolve().parent / "configs"
    source_dir = Path(__file__).resolve().parents[2] / "configs"
    configured = os.environ.get("EM_RECON_CONFIG_DIR")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser() / filename)
    candidates.extend((package_dir / filename, source_dir / filename))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return package_dir / filename


def get_conda_path() -> str:
    """获取 conda 可执行文件路径。

    优先级:
        1. 环境变量 CONDA_PATH
        2. 环境变量 CONDA_EXE
        3. PATH 中的 conda
        4. 当前用户目录下的 miniconda3/anaconda3，以及 POSIX /opt/conda
        5. 回退到 "conda"（依赖 PATH）

    Returns:
        conda 可执行文件路径。
    """
    configured = os.environ.get("CONDA_PATH")
    if configured and Path(configured).is_file():
        return configured

    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe and Path(conda_exe).is_file():
        return conda_exe

    on_path = shutil.which("conda")
    if on_path:
        return on_path

    home = Path.home()
    if os.name == "nt":
        candidates = [
            home / "miniconda3" / "condabin" / "conda.bat",
            home / "anaconda3" / "condabin" / "conda.bat",
            home / "Miniconda3" / "condabin" / "conda.bat",
            home / "Anaconda3" / "condabin" / "conda.bat",
        ]
    else:
        candidates = [
            home / "miniconda3" / "bin" / "conda",
            home / "anaconda3" / "bin" / "conda",
            Path("/opt/conda/bin/conda"),
        ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return "conda"


def get_conda_env() -> str:
    """获取 conda 环境名称。

    优先级:
        1. .env 文件中的 CONDA_ENV
        2. 回退到默认值 "myenv"

    Returns:
        conda 环境名称。
    """
    return os.environ.get("CONDA_ENV", "myenv")


def get_project_path(relative_path: str) -> Path:
    """获取项目内路径。

    Args:
        relative_path: 相对于项目根目录的路径。

    Returns:
        绝对路径。
    """
    return PROJECT_ROOT / relative_path
