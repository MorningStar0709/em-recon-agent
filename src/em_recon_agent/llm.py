"""LLM 客户端工厂：从 .env 加载 LLM 配置（支持任意 OpenAI 兼容服务）。

支持两种配置方式：
1. 通用 LLM_* 配置（默认）
2. MiMo 专用 MIMO_* 配置（优先级更高）
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


def _load_dotenv() -> None:
    """加载 .env 文件（如存在）。"""
    try:
        from dotenv import load_dotenv

        env_path = Path.cwd() / ".env"
        if env_path.is_file():
            load_dotenv(env_path)
            logger.info("Loaded .env from %s", env_path)
    except ImportError:
        logger.debug("python-dotenv not installed, skipping .env loading")


def create_chat_model(prefer_mimo: bool = True) -> ChatOpenAI | None:
    """创建 LLM 客户端（支持任意 OpenAI 兼容服务）。

    优先级：
      1. MiMo 配置 (MIMO_API_KEY / MIMO_BASE_URL / MIMO_MODEL_NAME)
      2. 通用 LLM 配置 (LLM_API_KEY / LLM_BASE_URL / LLM_MODEL)

    从环境变量读取配置：
      - MIMO_API_KEY / LLM_API_KEY (required)
      - MIMO_BASE_URL / LLM_BASE_URL (default: https://api.deepseek.com)
      - MIMO_MODEL_NAME / LLM_MODEL (default: deepseek-v4-flash)
      - LLM_TIMEOUT (default: 30)

    Args:
        prefer_mimo: 是否优先使用 MiMo 配置（默认 True）。

    Returns:
        ChatOpenAI 实例，或 None（API Key 缺失时）。
    """
    _load_dotenv()

    # 优先尝试 MiMo 配置
    if prefer_mimo:
        mimo_key = os.getenv("MIMO_API_KEY")
        mimo_base_url = os.getenv("MIMO_BASE_URL")
        if mimo_key and mimo_base_url:
            return _create_client(
                api_key=mimo_key,
                base_url=mimo_base_url,
                model=os.getenv("MIMO_MODEL_NAME", "mimo-v2.5-pro"),
                timeout=int(os.getenv("LLM_TIMEOUT", "60")),
            )

    # 回退到通用 LLM 配置
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        logger.warning("No LLM API key found (MIMO_API_KEY or LLM_API_KEY), Planner disabled")
        return None

    return _create_client(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        timeout=int(os.getenv("LLM_TIMEOUT", "30")),
    )


def _create_client(api_key: str, base_url: str, model: str, timeout: int) -> ChatOpenAI | None:
    """创建 ChatOpenAI 客户端实例。"""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        logger.error("langchain-openai not installed, Planner disabled")
        return None

    logger.info("Creating LLM client: base_url=%s, model=%s", base_url, model)
    return ChatOpenAI(
        api_key=api_key,  # type: ignore[arg-type]
        base_url=base_url,
        model=model,
        timeout=timeout,
        temperature=0.1,
    )
