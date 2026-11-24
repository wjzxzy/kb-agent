"""两路召回与 RRF 融合的纯函数。

为什么抽出来：这部分没有状态，进可单测、退可复用（批 3 的 Agent 里
"只查知识库"和"迭代改写 query 再查"走的都是这两个函数）。
"""
from __future__ import annotations

import numpy as np

from . import config


def dense_topk(vectors: np.ndarray, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
    """逐行点积 = 余弦相似度（两边都已 L2 归一化）。517 个块全扫也只有 0.2ms。"""
    cos = vectors @ query_vec
    order = np.argsort(-cos)[:k]
    return [(int(i), float(cos[i])) for i in order]


def fuse(dense: list[tuple[int, float]], sparse: list[tuple[int, float, int]]) -> dict[int, dict]:
    """RRF：每路按名次贡献 1/(k+rank)，两路同时命中的块自然排前。

    不用加权求和的原因见 retriever.py 顶部：两路分数量纲不同，权重没法讲清。
    """
    merged: dict[int, dict] = {}

    def slot(idx: int) -> dict:
        return merged.setdefault(idx, {"fused": 0.0, "dense_rank": None, "bm25_rank": None,
                                       "dense_cos": 0.0, "bm25_score": 0.0, "bm25_hits": 0})

    for r, (idx, cos) in enumerate(dense, start=1):
        s = slot(idx)
        s["fused"] += 1.0 / (config.FUSE_K + r)
        s["dense_rank"] = r
        s["dense_cos"] = cos
    for r, (idx, score, hits) in enumerate(sparse, start=1):
        s = slot(idx)
        s["fused"] += 1.0 / (config.FUSE_K + r)
        s["bm25_rank"] = r
        s["bm25_score"] = score
        s["bm25_hits"] = hits
    return merged
