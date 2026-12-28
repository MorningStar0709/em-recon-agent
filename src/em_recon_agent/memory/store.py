"""SqliteStore 工厂：构造带语义索引（或纯 KV 降级）的持久化记忆库

langgraph-checkpoint-sqlite 3.1.0 签名：
  SqliteStore(conn: sqlite3.Connection, *, deserializer=None, index=None, ttl=None)
  连接参数与官方 from_conn_string 一致：check_same_thread=False, isolation_level=None
  另启用 WAL + busy_timeout：跨进程并发写（agent 持库 + ingest CLI 同时写）不立即锁死
调用方负责关闭：store.conn.close()
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

from langgraph.store.sqlite import SqliteStore
from langgraph.store.sqlite.base import SqliteIndexConfig

from em_recon_agent.memory.embeddings import EmbedFn, _load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path.cwd()
DEFAULT_DB_PATH = str(PROJECT_ROOT / "data" / "memory" / "store.sqlite")

_BUSY_TIMEOUT_MS = 5000


def _resolve_db_path(db_path: str | None = None) -> Path:
    """解析库文件路径：相对路径锚定当前工作目录。

    优先级：显式 db_path > EM_MEMORY_DB 环境变量 > DEFAULT_DB_PATH。
    """
    raw = db_path or os.getenv("EM_MEMORY_DB")
    if not raw:
        return Path.cwd() / "data" / "memory" / "store.sqlite"
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def build_memory_store(
    db_path: str | None = None,
    embed_fn: EmbedFn | None = None,
    dims: int | None = None,
) -> SqliteStore:
    """构造 SqliteStore 实例。

    Args:
        db_path: SQLite 文件路径；相对路径锚定当前工作目录。None 时读
                 EM_MEMORY_DB，缺省 <cwd>/data/memory/store.sqlite（自动创建父目录）。
        embed_fn: embedding 函数；与 dims 同时提供时启用语义索引，
                  否则降级为纯 KV store（put/get/前缀 search 可用，无语义排序）。
        dims: 向量维度（须与 embed_fn 输出一致）。

    Returns:
        已完成 setup() 的 SqliteStore。调用方负责 store.conn.close()。
    """
    _load_dotenv()
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    index: SqliteIndexConfig | None = None
    if embed_fn is not None and dims is not None:
        index = SqliteIndexConfig(embed=embed_fn, dims=dims, fields=["text"])
    elif embed_fn is not None:
        logger.warning("embed_fn provided without dims, falling back to KV-only store")

    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
    store = SqliteStore(conn, index=index)
    store.setup()
    logger.info("Memory store ready: %s (semantic=%s)", path, index is not None)
    return store
