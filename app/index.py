"""索引的构建、落盘与加载。

为什么落在文件而不上向量库：300 个 chunk 用 numpy 暴力算余弦只要几毫秒，
引入 Chroma/Milvus 只会让"这条链路到底怎么跑的"变模糊，面试也讲不出取舍。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config, embed as embed_mod, ingest


@dataclass
class Index:
    chunks: list[dict]
    vectors: np.ndarray
    meta: dict


def build_index(
    corpus_dir: Path | str | None = None,
    embedder: embed_mod.HashingEmbedder | embed_mod.FastEmbedder | None = None,
) -> dict:
    """整条建索引链路：读文档 -> 切分 -> 向量化 -> 落盘。返回本次统计。"""
    corpus_dir = Path(corpus_dir) if corpus_dir else config.CORPUS_DIR
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"语料目录不存在：{corpus_dir}")

    t0 = time.perf_counter()
    manifest, chunks = ingest.build_chunks(corpus_dir)
    if not chunks:
        raise RuntimeError(f"{corpus_dir} 下没有切出任何 chunk，检查是不是空目录或切分规则有 bug")
    t_ingest = time.perf_counter() - t0

    embedder = embedder or embed_mod.load_embedder()
    t1 = time.perf_counter()
    vectors = embedder.embed([c.text for c in chunks]).astype(np.float32)
    t_embed = time.perf_counter() - t1

    if vectors.shape != (len(chunks), config.EMBED_DIM):
        raise RuntimeError(f"向量形状异常：{vectors.shape}，期望 ({len(chunks)}, {config.EMBED_DIM})")

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with config.CHUNKS_PATH.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.to_json() + "\n")
    np.save(config.VECTORS_PATH, vectors)

    meta = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "embedding_model": embedder.name,
        "degraded": embedder.degraded,
        "dim": config.EMBED_DIM,
        "n_docs": len(manifest),
        "n_chunks": len(chunks),
        "avg_chars": round(sum(c.n_chars for c in chunks) / len(chunks), 1),
        "min_chars": min(c.n_chars for c in chunks),
        "max_chars": max(c.n_chars for c in chunks),
        "docs": manifest,
    }
    config.META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    config.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.MANIFEST_PATH.write_text(
        json.dumps({"built_at": meta["built_at"], "docs": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {**meta, "t_ingest": round(t_ingest, 3), "t_embed": round(t_embed, 3), "t_total": round(t_ingest + t_embed, 3)}


def load_index() -> Index:
    if not config.CHUNKS_PATH.exists():
        raise FileNotFoundError("索引不存在，先跑：python -m app.cli ingest corpus")
    chunks = [
        json.loads(line)
        for line in config.CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    vectors = np.load(config.VECTORS_PATH)
    meta = json.loads(config.META_PATH.read_text(encoding="utf-8"))
    if vectors.shape[0] != len(chunks):
        raise RuntimeError(f"索引损坏：chunks={len(chunks)} 与 vectors={vectors.shape[0]} 不一致，重建索引")
    return Index(chunks=chunks, vectors=vectors, meta=meta)
