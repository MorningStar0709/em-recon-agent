"""历史文档入库：markdown 章节切分 + 幂等写入 SqliteStore

用法：
    uv run python -m em_recon_agent.memory.ingest --dry-run   # 只计数
    uv run python -m em_recon_agent.memory.ingest             # 真实入库
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

from langgraph.store.base import PutOp
from langgraph.store.sqlite import SqliteStore

from em_recon_agent.memory.embeddings import create_embed_fn, embed_dims_from_env
from em_recon_agent.memory.schema import (
    NS_ARCHIVE_REPORT,
    NS_ARCHIVE_RETRO,
    ArchiveDoc,
)
from em_recon_agent.memory.store import build_memory_store

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
DEFAULT_DIRS = [PROJECT_ROOT / "docs" / "retrospectives", PROJECT_ROOT / "docs" / "reports"]

MAX_SECTION_CHARS = 2000
PREAMBLE_SECTION = "(文首)"
_BROWSE_LIMIT = 100_000  # 前缀浏览上限（陈旧清理需枚举 namespace 内全部 key）

# 目录名 → namespace
_NS_BY_DIR = {
    "retrospectives": NS_ARCHIVE_RETRO,
    "reports": NS_ARCHIVE_REPORT,
}


def _extract_date(filename: str) -> str:
    m = re.search(r"(20\d{2}-\d{2}-\d{2})", filename)
    return m.group(1) if m else ""


def _doc_type_of(path: Path) -> str:
    if "retrospective" in path.name or path.parent.name == "retrospectives":
        return "retrospective"
    if "report" in path.name or path.parent.name == "reports":
        return "report"
    return "doc"


def _slug(text: str) -> str:
    return re.sub(r"\s+", "-", text.strip())[:30] or "x"


def _split_long_body(body: str) -> list[str]:
    """超 MAX_SECTION_CHARS 的正文按段落贪心再切；单段落超限则硬切"""
    if len(body) <= MAX_SECTION_CHARS:
        return [body]
    chunks: list[str] = []
    acc = ""
    for para in re.split(r"\n\s*\n", body):
        while len(para) > MAX_SECTION_CHARS:  # 单段落硬切
            if acc:
                chunks.append(acc)
                acc = ""
            chunks.append(para[:MAX_SECTION_CHARS])
            para = para[MAX_SECTION_CHARS:]
        candidate = f"{acc}\n\n{para}" if acc else para
        if len(candidate) > MAX_SECTION_CHARS:
            chunks.append(acc)
            acc = para
        else:
            acc = candidate
    if acc:
        chunks.append(acc)
    return chunks


def chunk_markdown(path: Path) -> list[ArchiveDoc]:
    """按二级标题（## ）切分 markdown，返回 ArchiveDoc 列表（含文首段落）

    代码围栏（```）内的 "## " 行不视为章节标题（脚本注释防误判）。
    """
    raw = path.read_text(encoding="utf-8")
    sections: list[tuple[str, str]] = []
    name = PREAMBLE_SECTION
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if name == PREAMBLE_SECTION:
            # 文首段去掉 H1 标题行；去掉后为空则不成块（避免标题-only 噪声块）
            body = "\n".join(x for x in body.splitlines() if not x.startswith("# ")).strip()
        if body:
            sections.append((name, body))

    in_fence = False
    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            continue
        if not in_fence and line.startswith("## "):
            flush()
            name, buf = line[3:].strip(), []
        else:
            buf.append(line)
    flush()

    date = _extract_date(path.name)
    doc_type = _doc_type_of(path)
    docs: list[ArchiveDoc] = []
    for section, body in sections:
        for piece in _split_long_body(body):
            text = piece if section == PREAMBLE_SECTION else f"## {section}\n{piece}"
            docs.append(
                ArchiveDoc(
                    text=text,
                    source=path.name,
                    section=section,
                    doc_type=doc_type,
                    date=date,
                )
            )
    return docs


def _delete_stale_keys(
    store: SqliteStore, ns: tuple[str, ...], filename: str, keep: set[str]
) -> int:
    """删除该文件在 namespace 中已入库但本次不再产生的陈旧 chunk（文档删节/改名残留）"""
    prefix = f"{filename}#"
    removed = 0
    for item in store.search(ns, limit=_BROWSE_LIMIT):
        if item.key.startswith(prefix) and item.key not in keep:
            store.delete(ns, item.key)
            removed += 1
    if removed:
        logger.info("removed %d stale chunk(s) for %s", removed, filename)
    return removed


def ingest_docs(
    store: SqliteStore,
    dirs: list[Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """扫描目录入库（幂等：key=文件名#序号-章节slug，同 key 覆盖写；陈旧 key 清除）

    写入走 store.batch：全部文本合并为一次 embedding 调用 + 单事务提交。

    Returns:
        dry_run=True → {"would_write": n}；
        否则 {"written": n, "removed_stale": n, "namespaces": {ns: count}}
    """
    target_dirs = dirs if dirs is not None else DEFAULT_DIRS
    # 按 (namespace, 文件名) 分组，便于逐文件做陈旧清理
    planned: dict[tuple[tuple[str, ...], str], list[tuple[str, ArchiveDoc]]] = {}
    for d in target_dirs:
        ns = _NS_BY_DIR.get(d.name)
        if ns is None:
            logger.warning("skip unknown dir (no namespace mapping): %s", d)
            continue
        for md in sorted(d.glob("*.md")):
            entries = [
                (f"{md.name}#{i:02d}-{_slug(doc.section)}", doc)
                for i, doc in enumerate(chunk_markdown(md))
            ]
            planned[(ns, md.name)] = entries

    total = sum(len(entries) for entries in planned.values())
    if dry_run:
        return {"would_write": total}

    removed = 0
    ops: list[PutOp] = []
    counts: dict[str, int] = {}
    for (put_ns, filename), entries in planned.items():
        removed += _delete_stale_keys(store, put_ns, filename, {k for k, _ in entries})
        ops.extend(
            PutOp(namespace=put_ns, key=key, value=doc.to_store_item(), index=None, ttl=None)
            for key, doc in entries
        )
        ns_label = ".".join(put_ns)
        counts[ns_label] = counts.get(ns_label, 0) + len(entries)
    if ops:
        store.batch(ops)
    return {"written": total, "removed_stale": removed, "namespaces": counts}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="历史文档入库（retrospectives + reports）")
    parser.add_argument("--dry-run", action="store_true", help="只统计将入库条目数，不写入")
    args = parser.parse_args()

    embed_fn = create_embed_fn()
    if embed_fn is None:
        logger.warning("embedding 未配置，条目将以纯 KV 写入（无语义索引）")
    store = build_memory_store(
        embed_fn=embed_fn,
        dims=embed_dims_from_env() if embed_fn is not None else None,
    )
    try:
        result = ingest_docs(store, dry_run=args.dry_run)
    finally:
        store.conn.close()
    print(result)


if __name__ == "__main__":
    main()
