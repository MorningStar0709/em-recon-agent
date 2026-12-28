"""chunk_markdown / ingest_docs 单元测试（零网络，关键词 one-hot fake embed）"""

from pathlib import Path

from em_recon_agent.memory.ingest import chunk_markdown, ingest_docs
from em_recon_agent.memory.schema import NS_ARCHIVE_REPORT, NS_ARCHIVE_RETRO
from em_recon_agent.memory.store import build_memory_store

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
    """关键词 one-hot 确定性向量：共享关键词余弦相似度更高（排序可断言）"""
    vecs: list[list[float]] = []
    for t in texts:
        low = t.lower()
        v = [(_WEIGHTS.get(kw, 1.0) if kw in low else 0.0) for kw in KEYWORDS]
        v.append(0.0)  # 第 16 维：兜底桶
        if not any(v):
            v[FAKE_DIMS - 1] = 1.0  # 兜底桶，避免零向量
        vecs.append(v)
    return vecs


def _make_corpus(tmp_path: Path) -> tuple[Path, Path]:
    """造 2 篇假 markdown：1 篇带日期前缀的 retrospective + 1 篇 report"""
    retro_dir = tmp_path / "docs" / "retrospectives"
    report_dir = tmp_path / "docs" / "reports"
    retro_dir.mkdir(parents=True)
    report_dir.mkdir(parents=True)

    (retro_dir / "retrospective-2026-07-28-nnunet.md").write_text(
        "# nnUNet 复盘\n\n"
        "前言：本次验证 nnUNet 训练管线。\n\n"
        "## 问题排查\n\n"
        "nnUNet 训练失败的根因是数据目录结构不符。\n\n"
        "## 结论\n\n"
        "修复后 Dice 达标。\n",
        encoding="utf-8",
    )
    (report_dir / "progress-mitonet.md").write_text(
        "# MitoNet 进展\n\n## 微调结果\n\nMitoNet 微调后 Dice 提升到 0.87。\n",
        encoding="utf-8",
    )
    return retro_dir, report_dir


def test_chunk_markdown_splits_sections_and_extracts_metadata(tmp_path: Path) -> None:
    """按 ## 切分；提取 section/date/doc_type"""
    retro_dir, _ = _make_corpus(tmp_path)
    path = retro_dir / "retrospective-2026-07-28-nnunet.md"
    docs = chunk_markdown(path)

    sections = [d.section for d in docs]
    assert "问题排查" in sections
    assert "结论" in sections
    assert all(d.date == "2026-07-28" for d in docs)
    assert all(d.doc_type == "retrospective" for d in docs)
    assert all(d.source == path.name for d in docs)
    body = next(d for d in docs if d.section == "问题排查")
    assert "训练失败" in body.text


def test_chunk_markdown_long_section_split(tmp_path: Path) -> None:
    """超过 2000 字符的章节按段落再切分"""
    long_para = "线粒体" * 400  # 1200 字符
    (tmp_path / "retrospective-2026-07-28-long.md").write_text(
        f"# 长文\n\n## 长章节\n\n{long_para}\n\n{long_para}\n\n{long_para}\n",
        encoding="utf-8",
    )
    docs = chunk_markdown(tmp_path / "retrospective-2026-07-28-long.md")
    long_docs = [d for d in docs if d.section == "长章节"]
    assert len(long_docs) >= 2
    assert all(len(d.text) <= 2100 for d in long_docs)  # 段落级切分允许小余量


def test_chunk_markdown_ignores_headings_inside_code_fence(tmp_path: Path) -> None:
    """代码围栏（```）内的 '## ' 行不视为章节标题，内容保留在正文"""
    (tmp_path / "retrospective-2026-07-28-fence.md").write_text(
        "# 围栏测试\n\n"
        "## 脚本示例\n\n"
        "说明文字。\n\n"
        "```powershell\n"
        "## 这是脚本注释不是标题\n"
        "Get-Process\n"
        "```\n",
        encoding="utf-8",
    )
    docs = chunk_markdown(tmp_path / "retrospective-2026-07-28-fence.md")
    sections = [d.section for d in docs]
    assert "脚本示例" in sections
    assert "这是脚本注释不是标题" not in sections
    body = next(d for d in docs if d.section == "脚本示例")
    assert "## 这是脚本注释不是标题" in body.text


def test_ingest_dry_run_counts_without_writing(tmp_path: Path) -> None:
    """dry_run=True 只计数不写入"""
    retro_dir, report_dir = _make_corpus(tmp_path)
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        result = ingest_docs(store, dirs=[retro_dir, report_dir], dry_run=True)
        assert result["would_write"] >= 3  # retro 3 段 + report 1 段
        assert store.search(("em_recon", "archive"), limit=100) == []
    finally:
        store.conn.close()


def test_ingest_writes_namespaces_and_searchable(tmp_path: Path) -> None:
    """写入对应 namespace；语义排序把最相关章节排第一；重复运行幂等"""
    retro_dir, report_dir = _make_corpus(tmp_path)
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        result = ingest_docs(store, dirs=[retro_dir, report_dir], dry_run=False)
        assert result["written"] >= 3

        # 计数断言：namespace 归属正确（前缀浏览，无语义）
        assert len(store.search(NS_ARCHIVE_RETRO, limit=100)) == 3
        assert len(store.search(NS_ARCHIVE_REPORT, limit=100)) == 1

        # 排序断言：query "训练失败" → 问题排查章节必须排第一（真实语义验证）
        retro_hits = store.search(NS_ARCHIVE_RETRO, query="训练失败", limit=10)
        assert retro_hits[0].value["section"] == "问题排查"

        # 幂等：同 key 覆盖，条目数不膨胀
        ingest_docs(store, dirs=[retro_dir, report_dir], dry_run=False)
        assert len(store.search(NS_ARCHIVE_RETRO, limit=100)) == 3
        assert len(store.search(NS_ARCHIVE_REPORT, limit=100)) == 1
    finally:
        store.conn.close()


def test_ingest_removes_stale_chunks_after_doc_shrinks(tmp_path: Path) -> None:
    """文档章节减少后重新入库：陈旧 key 被清除，不残留可被 search 命中的旧块"""
    retro_dir = tmp_path / "retrospectives"
    retro_dir.mkdir()
    md = retro_dir / "retrospective-2026-07-28-shrink.md"
    md.write_text(
        "# 标题\n\n## 章节一\n\nnnUNet 训练内容。\n\n## 章节二\n\nMitoNet 微调内容。\n",
        encoding="utf-8",
    )
    store = build_memory_store(str(tmp_path / "s.sqlite"), embed_fn=fake_embed, dims=FAKE_DIMS)
    try:
        ingest_docs(store, dirs=[retro_dir])
        assert len(store.search(NS_ARCHIVE_RETRO, limit=100)) == 2

        # 文档删节：章节二移除后重新入库
        md.write_text("# 标题\n\n## 章节一\n\nnnUNet 训练内容。\n", encoding="utf-8")
        result = ingest_docs(store, dirs=[retro_dir])
        assert result["removed_stale"] >= 1

        hits = store.search(NS_ARCHIVE_RETRO, limit=100)
        assert len(hits) == 1
        assert all("章节二" not in h.key for h in hits)
    finally:
        store.conn.close()
