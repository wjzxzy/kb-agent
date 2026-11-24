"""BM25 倒排检索（自己实现，不引第三方库）。

公式（Okapi BM25）：
    score(q, d) = Σ_{t∈q} idf(t) * (tf * (k1+1)) / (tf + k1 * (1 - b + b * |d|/avgdl))
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

为什么用 ln(1 + ...) 而不是经典 ln((N-df+0.5)/(df+0.5))：
经典式在 df 接近 N 时会变成负数，导致"出现次数越多分越低"的反直觉结果。
加 1 之后 idf 恒为正，且小 df 的稀有词仍然拿高分。
"""
from __future__ import annotations

import math
from collections import Counter

from .tokenize import tokens


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs_tokens)
        self.doc_tokens: list[set[str]] = [set(t) for t in docs_tokens]
        self.doc_len = [len(t) for t in docs_tokens]
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0

        # term -> {doc_id: tf}
        postings: dict[str, dict[int, int]] = {}
        for i, toks in enumerate(docs_tokens):
            for term, tf in Counter(toks).items():
                postings.setdefault(term, {})[i] = tf
        self.postings = postings
        self.idf = {
            term: math.log(1 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in postings.items()
        }

    @classmethod
    def from_chunks(cls, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> "BM25":
        """chunks 是 index 里的 dict 列表；索引文件是唯一的真相，不在这里再定义一遍结构。"""
        return cls([tokens(c["text"]) for c in chunks], k1=k1, b=b)

    def scores(self, query: str) -> tuple[list[float], list[int]]:
        """返回 (每个 doc 的分数, 每个 doc 命中的不同 query 词数)。

        第二项是拒答信号：问题里的词在文档里只命中 0~1 个，说明大概率不相关。
        """
        q_tokens = list(dict.fromkeys(tokens(query)))  # 去重但保序
        out = [0.0] * self.n_docs
        hits = [0] * self.n_docs
        for term in q_tokens:
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc_id, tf in plist.items():
                dl = self.doc_len[doc_id] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                out[doc_id] += idf * tf * (self.k1 + 1) / denom
                hits[doc_id] += 1
        return out, hits

    def topk(self, query: str, k: int) -> list[tuple[int, float, int]]:
        """返回 [(doc_id, score, 命中词数)]，按分数降序，只保留 score > 0。"""
        scores, hits = self.scores(query)
        order = sorted(range(self.n_docs), key=lambda i: scores[i], reverse=True)
        picked = [(i, scores[i], hits[i]) for i in order[:k] if scores[i] > 0]
        return picked
