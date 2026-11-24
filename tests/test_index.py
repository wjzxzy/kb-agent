"""索引落盘/加载的契约测试：形状、可复现、缺文件时报错清楚。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from app import config, embed, index


@pytest.fixture
def patched_paths(workdir, monkeypatch):
    """把索引写到 tmp 目录，避免测试污染真实 data/。"""
    out = workdir / "index"
    monkeypatch.setattr(config, "INDEX_DIR", out)
    monkeypatch.setattr(config, "CHUNKS_PATH", out / "chunks.jsonl")
    monkeypatch.setattr(config, "VECTORS_PATH", out / "vectors.npy")
    monkeypatch.setattr(config, "META_PATH", out / "meta.json")
    monkeypatch.setattr(config, "MANIFEST_PATH", workdir / "corpus" / "manifest.json")
    return workdir


def _make_corpus(root):
    corpus = root / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "a.md").write_text("# 甲\n## 甲一\n" + "这是一段用来测试索引的正文内容。" * 20, encoding="utf-8")
    (corpus / "b.md").write_text("# 乙\n简短内容。", encoding="utf-8")
    return corpus


def test_build_index_writes_all_artifacts(patched_paths):
    corpus = _make_corpus(patched_paths)
    stats = index.build_index(corpus, embedder=embed.HashingEmbedder())

    assert stats["n_docs"] == 2
    assert stats["n_chunks"] >= 2
    assert stats["dim"] == config.EMBED_DIM
    assert stats["degraded"] is True  # 哈希向量必须如实标记降级

    for path in (config.CHUNKS_PATH, config.VECTORS_PATH, config.META_PATH, config.MANIFEST_PATH):
        assert path.exists(), f"缺少产物 {path}"


def test_vectors_are_normalized_and_shaped(patched_paths):
    corpus = _make_corpus(patched_paths)
    stats = index.build_index(corpus, embedder=embed.HashingEmbedder())
    vectors = np.load(config.VECTORS_PATH)

    assert vectors.shape == (stats["n_chunks"], config.EMBED_DIM)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_load_index_roundtrip(patched_paths):
    corpus = _make_corpus(patched_paths)
    stats = index.build_index(corpus, embedder=embed.HashingEmbedder())
    loaded = index.load_index()

    assert len(loaded.chunks) == stats["n_chunks"]
    assert loaded.vectors.shape[0] == stats["n_chunks"]
    assert loaded.meta["embedding_model"] == embed.HashingEmbedder.name
    # 每条 chunk 的字段齐全，批 2 的检索与引用都依赖这些字段
    for key in ("chunk_id", "doc_id", "section_path", "text", "char_start", "char_end", "n_chars"):
        assert key in loaded.chunks[0]


def test_index_is_reproducible(patched_paths):
    corpus = _make_corpus(patched_paths)
    index.build_index(corpus, embedder=embed.HashingEmbedder())
    first = config.CHUNKS_PATH.read_text(encoding="utf-8")
    index.build_index(corpus, embedder=embed.HashingEmbedder())
    assert config.CHUNKS_PATH.read_text(encoding="utf-8") == first


def test_missing_corpus_raises_clearly(patched_paths):
    with pytest.raises(FileNotFoundError, match="语料目录不存在"):
        index.build_index(patched_paths / "nope", embedder=embed.HashingEmbedder())


def test_empty_corpus_raises_clearly(patched_paths):
    empty = patched_paths / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="没有切出任何 chunk"):
        index.build_index(empty, embedder=embed.HashingEmbedder())


def test_hash_embedder_discriminates_texts():
    emb = embed.HashingEmbedder()
    a, b = emb.embed(["梯度下降的原理", "红烧肉的做法"])
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-5)
    assert float(a @ b) < 0.9  # 不相关文本不该高度相似


def test_chunks_jsonl_is_one_object_per_line(patched_paths):
    corpus = _make_corpus(patched_paths)
    index.build_index(corpus, embedder=embed.HashingEmbedder())
    lines = [ln for ln in config.CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(json.loads(ln)["chunk_id"] for ln in lines)
