"""语料装载 + 切分编排：md 文件 -> chunk 列表 + 文档清单。

具体切法在 sections.py（按标题切节）和 chunks.py（按段落装块）里，
这里只负责"遍历 corpus 目录、给每个文档分配稳定的序号、产出 manifest"。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from . import config
from .chunks import Chunk, chunk_section, to_blocks  # noqa: F401 - 对外仍暴露这两个名字
from .sections import Section, split_sections  # noqa: F401


def read_docs(corpus_dir: Path) -> list[tuple[str, str]]:
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(corpus_dir.glob("*.md"))]


def build_chunks(corpus_dir: Path | None = None) -> tuple[list[dict], list[Chunk]]:
    """返回 (manifest 条目, chunks)。同一输入两次调用结果完全一致。"""
    corpus_dir = corpus_dir or config.CORPUS_DIR
    manifest, all_chunks = [], []
    for doc_id, text in read_docs(corpus_dir):
        sections = split_sections(text, fallback_title=doc_id)
        doc_chunks: list[Chunk] = []
        for sec in sections:
            doc_chunks.extend(chunk_section(sec, doc_id, len(doc_chunks)))
        all_chunks.extend(doc_chunks)
        manifest.append(
            {
                "doc_id": doc_id,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                "chars": len(text),
                "sections": len(sections),
                "chunks": len(doc_chunks),
            }
        )
    return manifest, all_chunks
