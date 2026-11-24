"""检索层：BM25 + 向量召回 -> RRF 融合 -> 邻接扩展 -> 拒答判定。

为什么融合用 RRF 而不是加权求和 BM25 分与余弦分：
两路分数尺度完全不同（BM25 可到 10+，余弦在 0~1），加权时权重怎么定都是拍脑袋；
RRF 只看名次（1/(k+rank)），不用归一化，换嵌入模型也不用重调权重。

为什么邻接扩展只进上下文、不参与排序：
上一块/下一块经常是同一条结论的上下文，塞进 prompt 有帮助；
但它们没被检索命中，如果允许它们挤进 top5，评测的 Recall@5 就注水了。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config
from .bm25 import BM25
from .context import build_context
from .fusion import dense_topk, fuse
from .index import Index, load_index


@dataclass
class Hit:
    chunk: dict
    fused: float
    rrf_rank: int  # 1-based
    dense_rank: int | None = None
    bm25_rank: int | None = None
    idx: int = -1
    dense_cos: float = 0.0
    bm25_score: float = 0.0
    bm25_hits: int = 0
    expanded: bool = False

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]


@dataclass
class SearchResult:
    query: str
    hits: list[Hit] = field(default_factory=list)
    context: list[dict] = field(default_factory=list)  # 给 prompt 用：命中块 + 邻接块
    refused: bool = False
    reason: str = ""


class Retriever:
    def __init__(self, index: Index, embedder, bm25: BM25 | None = None):
        self.index = index
        self.chunks = index.chunks
        self.vectors = index.vectors
        self.embedder = embedder
        self.bm25 = bm25 or BM25.from_chunks(self.chunks, config.BM25_K1, config.BM25_B)
        # 降级索引一律不做语义拒答：哈希向量的余弦没有意义，硬套阈值只会误伤
        self.degraded = bool(index.meta.get("degraded"))
        # doc_id -> [按 seq 排序的 chunk 下标]，供邻接扩展查前后块
        self._by_doc: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self._by_doc.setdefault(c["doc_id"], []).append(i)
        for ids in self._by_doc.values():
            ids.sort(key=lambda i: self.chunks[i]["seq"])

    @classmethod
    def load(cls, embedder=None) -> "Retriever":
        """查询向量必须和索引向量同一套模型，否则余弦相似度毫无意义。

        索引里记了 degraded=True，就说明当初是用 hashing 建的，
        这里必须也用 hashing——否则 fastembed 会先去联网下载模型、失败再降级，
        白白卡 40 秒（这是实测过的坑）。
        """
        from .embed import HashingEmbedder, load_embedder

        idx = load_index()
        if embedder is None:
            embedder = HashingEmbedder() if idx.meta.get("degraded") else load_embedder()
        return cls(idx, embedder)

    # ------------------------------------------------------------ 对外接口
    def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        use_dense: bool = True,
        use_bm25: bool = True,
        expand: bool = True,
    ) -> SearchResult:
        """四个开关是给消融实验用的：关掉某一路就能得到"只用 BM25"这类对照。"""
        top_k = top_k or config.TOP_K
        dense = dense_topk(self.vectors, self.embedder.embed([query])[0], config.RECALL_K) if use_dense else []
        sparse = self.bm25.topk(query, config.RECALL_K) if use_bm25 else []

        if use_dense and use_bm25:
            merged = fuse(dense, sparse)
        elif use_dense:  # 只用向量：直接按余弦排
            merged = fuse(dense, [])
        elif use_bm25:  # 只用 BM25：按 BM25 分排
            merged = fuse([], sparse)
        else:
            raise ValueError("至少保留一路召回")

        ranked = sorted(merged.items(), key=lambda kv: kv[1]["fused"], reverse=True)
        hits: list[Hit] = []
        for rank, (idx, sig) in enumerate(ranked[:top_k], start=1):
            hits.append(Hit(chunk=self.chunks[idx], fused=sig["fused"], rrf_rank=rank, idx=idx, **{
                k: sig[k] for k in ("dense_rank", "bm25_rank", "dense_cos", "bm25_score", "bm25_hits")
            }))

        if not (use_dense and use_bm25):
            hits = self._rerank_single(hits, use_dense)

        return self._decide(query, hits, expand, use_dense, use_bm25)

    def _rerank_single(self, hits, use_dense) -> list[Hit]:
        """单路模式下 RRF 分一样（都只有一路），改用本路原始分排序，否则顺序没意义。"""
        for h in hits:
            h.fused = h.dense_cos if use_dense else h.bm25_score
        hits.sort(key=lambda h: h.fused, reverse=True)
        for rank, h in enumerate(hits, start=1):
            h.rrf_rank = rank
        return hits

    def _decide(self, query: str, hits: list[Hit], expand: bool, use_dense: bool, use_bm25: bool) -> SearchResult:
        if not hits:
            return SearchResult(query=query, refused=True, reason="检索不到任何块")
        result = SearchResult(query=query, hits=hits)
        top = hits[0]
        reasons: list[str] = []

        if self.degraded:
            # 降级模式只保留"完全没命中"这一条硬规则，宁可答错也不谎称会拒答
            result.reason = "" if not reasons else reasons[0]
        else:
            cos = top.dense_cos if use_dense else None
            n_hits = top.bm25_hits if use_bm25 else None
            if cos is not None and cos < config.REFUSE_COS_HARD:
                reasons.append(f"最相关块余弦 {cos:.3f} < {config.REFUSE_COS_HARD}")
            elif (cos is not None and n_hits is not None
                  and n_hits <= config.REFUSE_MIN_HITS and cos < config.REFUSE_COS_SOFT):
                reasons.append(f"只命中 {n_hits} 个查询词且余弦 {cos:.3f} < {config.REFUSE_COS_SOFT}")
            elif n_hits is not None and cos is None and n_hits <= 1:
                reasons.append(f"只命中 {n_hits} 个查询词（无向量信号）")
        if reasons:
            result.refused = True
            result.reason = "；".join(reasons)
        result.context = build_context(self.chunks, hits, self._by_doc, expand)
        return result
