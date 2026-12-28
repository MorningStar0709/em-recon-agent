"""build_memory_store / create_embed_fn 单元测试（零网络，关键词 one-hot fake embed）"""

import os
from pathlib import Path

import pytest

from em_recon_agent.memory.embeddings import create_embed_fn
from em_recon_agent.memory.schema import ArchiveDoc
from em_recon_agent.memory.store import PROJECT_ROOT, _resolve_db_path, build_memory_store

# 15 个关键词桶 + 1 个兜底桶；失败 加权 3.0（区分性关键词）
KEYWORDS = [
    "nnunet",
    "mitonet",
    "训练",
    "失败",
    "微调",
    "dice",
    "线粒体",
    "数据",
    "分割",
    "模型",
    "复盘",
    "报告",
    "排查",
    "修复",
    "验证",
]
_WEIGHTS = {"失败": 3.0}
FAKE_DIMS = 16


def fake_embed(texts: list[str]) -> list[list[float]]:
    """关键词 one-hot 确定性向量：共享关键词的文本余弦相似度更高（排序可断言）。

    与内置 hash() 不同，本实现跨进程稳定且相似度有语义，可真实验证 search 排序。
    """
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        v = [(_WEIGHTS.get(kw, 1.0) if kw in low else 0.0) for kw in KEYWORDS]
        v.append(0.0)  # 第 16 维：兜底桶
        if not any(v):
            v[FAKE_DIMS - 1] = 1.0  # 兜底桶，避免零向量（cosine 除零）
        vecs.append(v)
    return vecs


def _close(store) -> None:  # noqa: ANN001 — 测试辅助，store 为 SqliteStore
    store.conn.close()


def test_build_store_with_fake_embed_usable(tmp_path) -> None:  # noqa: ANN001
    """embed_fn + dims 齐备 → 带语义索引的可用 store"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        store.put(("t",), "k1", {"text": "hello"})
        assert store.get(("t",), "k1").value["text"] == "hello"
    finally:
        _close(store)


def test_put_archivedoc_then_search_roundtrip(tmp_path) -> None:  # noqa: ANN001
    """ArchiveDoc 入库后可被语义 search 命中，且相关条目排在无关条目之前"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        doc = ArchiveDoc(
            text="nnUNet 训练失败的排查记录",
            source="retro.md",
            section="问题排查",
            doc_type="retrospective",
            date="2026-07-28",
        )
        ns = ("em_recon", "archive", "retrospectives")
        store.put(ns, "retro.md#1", doc.to_store_item())
        store.put(ns, "other.md#1", {"text": "matplotlib 绘图配色方案"})  # 无关干扰项
        hits = store.search(ns, query="训练失败", limit=5)
        assert hits[0].key == "retro.md#1"  # 排序断言：相关条目第一（非仅计数）
        assert hits[0].value["doc_type"] == "retrospective"
    finally:
        _close(store)


def test_semantic_search_ranks_relevant_first(tmp_path) -> None:  # noqa: ANN001
    """语义排序真实有效：共享关键词的文档排在无关文档之前"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        store.put(("t",), "a", {"text": "nnUNet 训练失败的排查记录"})
        store.put(("t",), "b", {"text": "matplotlib 绘图配色方案"})
        hits = store.search(("t",), query="训练失败", limit=5)
        assert hits[0].key == "a"
    finally:
        _close(store)


def test_search_filter_by_doc_type(tmp_path) -> None:  # noqa: ANN001
    """filter 元数据过滤生效：只返回 doc_type 匹配的条目"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        ns = ("em_recon", "archive")
        store.put(ns + ("retrospectives",), "a#1", {"text": "x", "doc_type": "retrospective"})
        store.put(ns + ("reports",), "b#1", {"text": "y", "doc_type": "report"})
        hits = store.search(ns, query="x", limit=10, filter={"doc_type": "report"})
        assert [h.key for h in hits] == ["b#1"]
    finally:
        _close(store)


def test_build_store_without_embed_degrades_to_kv(tmp_path) -> None:  # noqa: ANN001
    """embed_fn=None → 纯 KV 降级：put/get 可用，不抛异常"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=None)
    try:
        store.put(("t",), "k1", {"text": "kv only"})
        assert store.get(("t",), "k1").value["text"] == "kv only"
    finally:
        _close(store)


def test_store_enables_wal_and_busy_timeout(tmp_path) -> None:  # noqa: ANN001
    """WAL + busy_timeout 启用：跨进程并发写不应立即 database is locked"""
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=None)
    try:
        mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        busy = store.conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert mode == "wal"
        assert int(busy) >= 5000
    finally:
        _close(store)


def test_resolve_db_path_relative_anchored_to_project_root(tmp_path: Path) -> None:
    """相对 db_path 锚定项目根而非 cwd（防 docs/ 下运行建出分裂脑库）"""
    resolved = _resolve_db_path("data/memory/x.sqlite")
    assert resolved == PROJECT_ROOT / "data" / "memory" / "x.sqlite"
    abs_path = tmp_path / "elsewhere" / "x.sqlite"
    assert _resolve_db_path(str(abs_path)) == abs_path


def test_create_embed_fn_returns_none_when_unconfigured(monkeypatch) -> None:  # noqa: ANN001
    """EMBED_PROVIDER 未设置（conftest 已隔离真实 .env）→ 返回 None（降级信号）"""
    monkeypatch.delenv("EMBED_PROVIDER", raising=False)
    assert create_embed_fn() is None


def test_create_embed_fn_local_load_failure_degrades_to_none(monkeypatch) -> None:  # noqa: ANN001
    """本地模型加载失败（离线/下载失败/权重损坏）→ 降级 None，不向上抛异常"""
    sentence_transformers = pytest.importorskip("sentence_transformers")

    def _boom(*args, **kwargs):  # noqa: ANN001, ANN202
        raise RuntimeError("offline: cannot download model")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _boom)
    assert create_embed_fn(provider="local") is None
