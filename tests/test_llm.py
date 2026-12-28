"""LLM 客户端工厂测试。"""

from __future__ import annotations

import os
from unittest.mock import patch

from em_recon_agent.llm import create_chat_model


def test_create_chat_model_with_env() -> None:
    """从环境变量创建 LLM 客户端（禁用 MiMo 优先）。"""
    with patch.dict(
        os.environ,
        {
            "LLM_API_KEY": "test-api-key",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_MODEL": "deepseek-v4-flash",
            "LLM_TIMEOUT": "30",
        },
    ):
        # 禁用 MiMo 优先，测试通用 LLM 配置
        llm = create_chat_model(prefer_mimo=False)
        assert llm is not None
        assert llm.model_name == "deepseek-v4-flash"


def test_create_chat_model_mimo_priority() -> None:
    """MiMo 配置优先于通用 LLM 配置。"""
    with patch.dict(
        os.environ,
        {
            "MIMO_API_KEY": "test-token",
            "MIMO_BASE_URL": "https://token-plan-cn.xiaomimimo.com/v1",
            "MIMO_MODEL_NAME": "mimo-v2.5-pro",
            "LLM_API_KEY": "test-api-key",
            "LLM_BASE_URL": "https://api.deepseek.com",
            "LLM_MODEL": "deepseek-v4-flash",
        },
    ):
        llm = create_chat_model(prefer_mimo=True)
        assert llm is not None
        assert llm.model_name == "mimo-v2.5-pro"


def test_create_chat_model_missing_key() -> None:
    """缺少 API Key 时返回 None。"""
    with patch.dict(os.environ, {}, clear=True), patch("em_recon_agent.llm._load_dotenv"):
        # 确保 LLM_API_KEY 不存在（且不从 .env 重新加载）
        os.environ.pop("LLM_API_KEY", None)
        os.environ.pop("MIMO_API_KEY", None)
        llm = create_chat_model()
        assert llm is None
