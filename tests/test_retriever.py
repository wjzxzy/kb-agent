"""检索层的单元测试：RRF 融合、单路模式、拒答规则、邻接扩展。"""
from __future__ import annotations

import numpy as np
import pytest

from app import config
from app.embed import HashingEmbedder
from app.retriever import Retriever


def _chunk(i: int, text: str, doc: str = "d", seq: int | None = None) -> dict:
    return {"chunk_id": f"{doc}#{i}", "doc_id": doc, "section_path": f"{doc} > 节{seq if seq is not None else i}",
            "seq": seq if seq is not None else i, "text": text, "char_start": i * 10,
            "char_end": i * 10 + len(text), "n_chars": len(text), "has_code": False}


class _Index:
    def __init__(self, chunks: list[dict], degraded: bool = True):
        self.chunks = chunks
        self.vectors = HashingEmbedder().embed([c["text"] for c in chunks])
        self.meta = {"embedding_model": "hashing-2gram-512", "dim": 512, "degraded": degraded,
                     "n_chunks": len(chunks), "n_docs": len({c["doc_id"] for c in chunks})}


def _chunks() -> list[dict]:
    return [
        _chunk(0, "余弦相似度只看向量方向，欧氏距离看绝对距离。"),
        _chunk(1, "BM25 用词频和逆文档频率打分，倒排索引加速。"),
        _chunk(2, "今天天气不错，适合出门散步。"),
    ]


@pytest.fixture()
def retriever() -> Retriever:
    """降级索引：语义拒答规则不生效，只保留"完全没命中"这条硬规则。"""
    return Retriever(_Index(_chunks()), HashingEmbedder())


@pytest.fixture()
def real_retriever() -> Retriever:
    """假装是真实模型索引（向量仍是哈希算的，但 meta 里 degraded=False），用来测余弦阈值规则。"""
    return Retriever(_Index(_chunks(), degraded=False), HashingEmbedder())


def test_search_respects_top_k(retriever):
    result = retriever.search("余弦相似度", top_k=2)
    assert len(result.hits) == 2
    assert [h.rrf_rank for h in result.hits] == [1, 2]


def test_bm25_only_search_finds_keyword_chunk(retriever):
    result = retriever.search("倒排索引", use_dense=False, expand=False)
    assert result.hits[0].chunk["chunk_id"] == "d#1"
    assert result.hits[0].bm25_rank == 1
    assert result.hits[0].dense_rank is None


def test_dense_only_search_has_no_bm25_rank(retriever):
    result = retriever.search("余弦相似度", use_bm25=False, expand=False)
    assert result.hits[0].dense_rank == 1
    assert all(h.bm25_rank is None for h in result.hits)


def test_both_channels_off_is_an_error(retriever):
    with pytest.raises(ValueError):
        retriever.search("余弦", use_dense=False, use_bm25=False)


def test_rrf_score_is_sum_of_reciprocal_ranks(retriever):
    result = retriever.search("余弦相似度", expand=False)
    for hit in result.hits:
        expected = 0.0
        if hit.dense_rank:
            expected += 1 / (config.FUSE_K + hit.dense_rank)
        if hit.bm25_rank:
            expected += 1 / (config.FUSE_K + hit.bm25_rank)
        assert hit.fused == pytest.approx(expected)


def test_both_channel_hit_beats_single_channel_hit(retriever):
    """两路都命中的块必须排在被一路命中的块前面——这就是 RRF 的全部意义。"""
    result = retriever.search("倒排索引 BM25", expand=False)
    both = [h for h in result.hits if h.dense_rank and h.bm25_rank]
    single = [h for h in result.hits if bool(h.dense_rank) ^ bool(h.bm25_rank)]
    if both and single:
        assert min(h.fused for h in both) >= max(h.fused for h in single)


def test_refuse_when_nothing_matches(retriever):
    result = retriever.search("量子计算", use_dense=False)
    assert result.refused is True
    assert "拒答" in result.reason or "检索不到" in result.reason


def test_cosine_threshold_refuses_even_when_hits_exist(real_retriever, monkeypatch):
    monkeypatch.setattr(config, "REFUSE_COS_HARD", 1.0)  # 高于任何余弦
    result = real_retriever.search("欧氏")
    assert result.refused is True
    assert "余弦" in result.reason


def test_soft_rule_needs_both_low_cos_and_few_hits(real_retriever, monkeypatch):
    monkeypatch.setattr(config, "REFUSE_COS_HARD", 0.0)   # 关掉硬规则
    monkeypatch.setattr(config, "REFUSE_COS_SOFT", 1.0)   # 软规则全开
    monkeypatch.setattr(config, "REFUSE_MIN_HITS", 0)     # 命中词数条件基本不成立
    assert real_retriever.search("余弦相似度").refused is False


def test_degraded_index_never_uses_cosine_rules(retriever, monkeypatch):
    """降级索引即便把阈值调到必然命中，也不能拒答——哈希余弦没有语义，硬套只会误伤。"""
    monkeypatch.setattr(config, "REFUSE_COS_HARD", 1.0)
    assert retriever.search("余弦相似度怎么用").refused is False


def test_answerable_query_is_not_refused(retriever):
    assert retriever.search("余弦相似度怎么用").refused is False


def test_expansion_adds_context_but_not_hits(retriever):
    plain = retriever.search("余弦相似度", top_k=1, expand=False)
    expanded = retriever.search("余弦相似度", top_k=1, expand=True)
    assert len(plain.hits) == len(expanded.hits) == 1
    assert len(expanded.context) >= len(plain.context)
    assert any(c["_expanded"] for c in expanded.context) or len(expanded.context) == 1


def test_context_is_sorted_and_deduplicated(retriever):
    result = retriever.search("余弦相似度 倒排索引", top_k=3, expand=True)
    ids = [c["chunk_id"] for c in result.context]
    assert len(ids) == len(set(ids))
    keys = [(c["doc_id"], c["char_start"]) for c in result.context]
    assert keys == sorted(keys)
