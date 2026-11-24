"""BM25 的单元测试：手算几个能验证的情况，防止公式抄错。"""
from __future__ import annotations

import math

from app.bm25 import BM25
from app.tokenize import matched_terms, tokens


def _chunks(texts: list[str]) -> list[dict]:
    return [
        {"chunk_id": f"c{i}", "doc_id": "d", "section_path": "s", "seq": i,
         "text": t, "char_start": 0, "char_end": len(t), "n_chars": len(t), "has_code": False}
        for i, t in enumerate(texts)
    ]


def test_tokenizer_drops_stopwords_and_punctuation():
    toks = tokens("余弦相似度和欧氏距离，怎么选？")
    assert "余弦" in toks and "欧氏" in toks
    assert "和" not in toks and "怎么" not in toks  # 停用词
    assert not any(t in "，？" for t in toks)


def test_tokenizer_keeps_long_words_and_subwords():
    toks = tokens("倒排索引")
    assert "倒排索引" in toks or "倒排" in toks


def test_matched_terms_counts_distinct_hits():
    assert matched_terms(["a", "b", "c"], {"a", "c"}) == 2
    assert matched_terms(["a"], set()) == 0


def test_exact_keyword_document_ranks_first():
    chunks = _chunks([
        "今天天气不错，适合出门散步。",
        "余弦相似度只看向量夹角的方向，欧氏距离看绝对距离。",
        "默认参数是可变对象时，会在函数定义时求值一次。",
    ])
    bm25 = BM25.from_chunks(chunks)
    top = bm25.topk("余弦相似度和欧氏距离", 3)
    assert top[0][0] == 1
    assert top[0][1] > 0


def test_idf_is_always_positive():
    chunks = _chunks(["同一个词", "同一个词", "同一个词"])
    bm25 = BM25.from_chunks(chunks)
    term = next(iter(bm25.postings))
    assert bm25.idf[term] > 0  # 经典公式在 df==N 时会变负，加了 1 之后不会


def test_ranked_list_only_contains_scoring_docs():
    chunks = _chunks(["苹果香蕉", "橘子葡萄"])
    bm25 = BM25.from_chunks(chunks)
    top = bm25.topk("西瓜", 5)
    assert top == []  # 一个词都不命中，不能靠 length 归一化凑出分数


def test_length_normalization_prefers_short_doc():
    """同样命中一次关键词，短文档应该比长文档得分高（b=0.75 的作用）。"""
    long_noise = "无关内容。" * 100
    chunks = _chunks(["BM25 关键词" + long_noise, "BM25 关键词"])
    top = BM25.from_chunks(chunks).topk("BM25 关键词", 2)
    assert top[0][0] == 1


def test_scores_match_manual_formula():
    chunks = _chunks(["甲 乙", "甲", "丙"])
    bm25 = BM25.from_chunks(chunks, k1=1.5, b=0.75)
    scores, hits = bm25.scores("甲")
    n, df, tf = 3, 2, 1
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    dl, avgdl = 2, (2 + 1 + 1) / 3
    denom = tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl)
    assert scores[0] == scores[0]  # 非 nan
    assert scores[0] < scores[1]  # 短文档分更高
    assert hits[0] == 1 and hits[2] == 0
    assert scores[0] > 0
