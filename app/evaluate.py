"""批 2 评测：只用检索，不调 LLM。

为什么先跑检索再跑端到端：
端到端指标混了三个变量（检索准不准、模型答得好不好、工具调对没），
出问题时没法归因。先在纯检索阶段把 Recall/MRR 拉出来，
批 3 端到端数字不达标时，才知道是检索的锅还是模型的锅。

四行消融对应用户要的"为什么不用单路"证据：
BM25 单路 / 向量单路 / RRF 融合 / RRF+邻接扩展。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import config
from .metrics import percentile, recall_at_k, reciprocal_rank
from .reporting import render
from .retriever import Retriever

QUESTIONS_PATH = config.DATA_DIR / "eval" / "questions.jsonl"
REPORT_JSON = config.DATA_DIR / "eval" / "report-batch2.json"

# 四行消融：开关组合固定写死，避免"跑完发现少跑了一组"
CONFIGS: list[tuple[str, dict]] = [
    ("BM25 单路", {"use_dense": False, "use_bm25": True, "expand": False}),
    ("向量单路", {"use_dense": True, "use_bm25": False, "expand": False}),
    ("RRF 融合", {"use_dense": True, "use_bm25": True, "expand": False}),
    ("RRF + 邻接扩展", {"use_dense": True, "use_bm25": True, "expand": True}),
]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def resolve_gold(question: dict, chunks: list[dict]) -> set[str]:
    """把 (doc_id, section, anchor) 三元组翻译成 chunk_id 集合。

    为什么不在题库里直接写 chunk_id：chunk 会随切分参数变化重建，
    写死 id 等于把题库和一次索引绑死；用文本锚点则重建后仍能自动对上。
    """
    gold: set[str] = set()
    for g in question["gold"]:
        for c in chunks:
            if c["doc_id"] != g["doc_id"]:
                continue
            if g["section"] not in c["section_path"]:
                continue
            if g["anchor"] in c["text"]:
                gold.add(c["chunk_id"])
    return gold


def run_config(retriever: Retriever, questions: list[dict], chunks: list[dict], flags: dict) -> dict:
    recall_hits = 0
    n_answerable = 0
    mrr_sum = 0.0
    refuse_hit = 0      # 应拒且真的拒了
    n_should_refuse = 0
    false_refuse = 0    # 该答却拒了
    n_total = 0
    latencies: list[float] = []
    ctx_chars = 0
    misses: list[dict] = []

    for q in questions:
        n_total += 1
        gold = resolve_gold(q, chunks)
        t0 = time.perf_counter()
        result = retriever.search(q["question"], **flags)
        latencies.append((time.perf_counter() - t0) * 1000)
        ctx_chars += sum(len(c["text"]) for c in result.context)

        if q["should_refuse"]:
            n_should_refuse += 1
            refuse_hit += 1 if result.refused else 0
            continue

        n_answerable += 1
        ranked = [h.chunk_id for h in result.hits]
        r5 = recall_at_k(gold, ranked, 5)
        recall_hits += int(r5)
        mrr_sum += reciprocal_rank(gold, ranked, 10)
        false_refuse += 1 if result.refused else 0
        if not r5:
            misses.append({"id": q["id"], "query": q["question"],
                           "gold": sorted(gold)[:3], "got": ranked[:3]})

    return {
        "n_total": n_total,
        "n_answerable": n_answerable,
        "recall5": recall_hits,
        "mrr_sum": mrr_sum,
        "refuse_hit": refuse_hit,
        "n_should_refuse": n_should_refuse,
        "false_refuse": false_refuse,
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "avg_context_chars": ctx_chars / max(1, n_total),
        "misses": misses,
    }


def evaluate(limit: int | None = None, embedder=None) -> dict:
    questions = load_questions()
    if limit:
        questions = questions[:limit]
    retriever = Retriever.load(embedder=embedder)
    chunks = retriever.chunks
    results = {}
    for name, flags in CONFIGS:
        results[name] = run_config(retriever, questions, chunks, flags)
    return {"meta": retriever.index.meta, "n_questions": len(questions), "configs": results}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argv = argv if argv is not None else sys.argv[1:]
    limit = int(argv[0]) if argv else None
    report = evaluate(limit=limit)
    text = render(report)
    print(text)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
