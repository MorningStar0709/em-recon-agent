"""Embedding factory for the LangGraph store, configured through EMBED_*.

- openai_compatible: POST {EMBED_BASE_URL}/embeddings
- local: a sentence-transformers model (CPU)
- unset or unavailable: return None so callers use a KV-only store
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

EmbedFn = Callable[[Sequence[str]], list[list[float]]]

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_LOCAL_DIMS = 512


def _load_dotenv() -> None:
    """加载 .env 文件（如存在）。与 llm.py 同款逻辑（叶子包约束，不 import 项目包）。"""
    try:
        from dotenv import load_dotenv

        env_path = Path.cwd() / ".env"
        if env_path.is_file():
            load_dotenv(env_path)
            logger.info("Loaded .env from %s", env_path)
    except ImportError:
        logger.debug("python-dotenv not installed, skipping .env loading")


def create_embed_fn(provider: str | None = None) -> EmbedFn | None:
    """创建 embedding 函数。

    Args:
        provider: 显式指定 provider（"openai_compatible" / "local"）；
                  None 时读 EMBED_PROVIDER 环境变量。

    Returns:
        embed callable（list[str] -> list[list[float]]），未配置时返回 None。
    """
    _load_dotenv()
    provider = provider or os.getenv("EMBED_PROVIDER")
    if not provider:
        logger.info("EMBED_PROVIDER not set, semantic search disabled (KV-only store)")
        return None
    if provider == "openai_compatible":
        return _create_openai_compatible_fn()
    if provider == "local":
        return _create_local_fn()
    logger.warning("Unknown EMBED_PROVIDER=%r, semantic search disabled", provider)
    return None


def embed_dims_from_env(default: int = DEFAULT_LOCAL_DIMS) -> int:
    """从 EMBED_DIMS 环境变量读取向量维度（默认 512 = bge-small-zh-v1.5）。"""
    _load_dotenv()
    return int(os.getenv("EMBED_DIMS", str(default)))


def _create_openai_compatible_fn() -> EmbedFn | None:
    """OpenAI 兼容 API embedding（百炼 text-embedding-v4 等）。"""
    import httpx

    base_url = os.getenv("EMBED_BASE_URL")
    api_key = os.getenv("EMBED_API_KEY")
    model = os.getenv("EMBED_MODEL")
    if not (base_url and api_key and model):
        logger.warning("EMBED_BASE_URL/EMBED_API_KEY/EMBED_MODEL incomplete, disabled")
        return None
    url = f"{base_url.rstrip('/')}/embeddings"

    def embed(texts: Sequence[str]) -> list[list[float]]:
        resp = httpx.post(
            url,
            json={"model": model, "input": list(texts)},
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        return [item["embedding"] for item in data]

    return embed


def _create_local_fn() -> EmbedFn | None:
    """本地 sentence-transformers embedding（lazy import，CPU 推理）。"""
    model_name = os.getenv("EMBED_MODEL", DEFAULT_LOCAL_MODEL)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.warning("sentence-transformers not installed, semantic search disabled")
        return None
    try:
        model = SentenceTransformer(model_name, device="cpu")
    except Exception as exc:  # 离线/下载失败/权重损坏 → 降级纯 KV（与未配置同语义）
        logger.warning(
            "local embedding model %r unavailable (%s), semantic search disabled",
            model_name,
            exc,
        )
        return None

    def embed(texts: Sequence[str]) -> list[list[float]]:
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, vec)) for vec in vectors]

    return embed
