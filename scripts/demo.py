"""一条命令把项目跑一遍：索引 -> 检索 -> 问答 -> 评测摘要。

为什么要有这个脚本：面试现场手忙脚乱地敲四五条命令、再解释每个参数，是最容易翻车的环节。
这个脚本按"对方最想看什么"的顺序跑，每步都打印一句"这说明什么"。

    python scripts/demo.py            # 完整（含一次真模型问答，约 ¥0.005）
    python scripts/demo.py --offline  # 不调 LLM、不花钱（现场断网也能跑）
    python scripts/demo.py --fast     # 跳过建索引（已有索引时）

注意：必须在仓库根目录执行（脚本里 import app），并且需要 .pysite 在 PYTHONPATH
（这台机器的 tempfile 权限补丁，换机器可去掉）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def title(text: str) -> None:
    print(f"\n{'=' * 66}\n{text}\n{'=' * 66}")


def step1_index(fast: bool) -> bool:
    """建索引。已有索引且不要求重建就跳过。"""
    from app import config

    idx = config.INDEX_DIR / "meta.json"
    if fast and idx.exists():
        print(f"[跳过] 已有索引：{idx}")
        return True

    title("1/4 建索引：8 篇 md -> 517 个块")
    from app import ingest, index

    t0 = time.perf_counter()
    stats = index.build_index()
    seg = (time.perf_counter() - t0) * 1000
    print(
        f"  文档 {stats['n_docs']} 篇  chunk {stats['n_chunks']} 个  "
        f"平均 {stats['avg_chars']:.1f} 字  耗时 {seg:.0f} ms"
    )
    print("  嵌入模型:", stats.get("embedding_model", "?"))
    print("  说明：块 = 标题路径 + 正文；代码块与表格不切开；块间 80 字重叠。")
    return True


def step2_search() -> None:
    title("2/4 检索：不调模型，5ms 出结果（这一步证明召回可解释）")
    from app import retriever as retr_mod

    r = retr_mod.Retriever.load()
    for q in ("为什么混合检索要加关键词那一路", "余弦相似度和欧氏距离怎么选"):
        res = r.search(q, top_k=3)
        print(f"\n  问：{q}")
        for hit in res.hits[:3]:
            marks = []
            if hit.bm25_rank:
                marks.append(f"BM25#{hit.bm25_rank}")
            if hit.dense_rank:
                marks.append(f"向量#{hit.dense_rank}")
            print(f"    [{hit.rrf_rank}] {hit.chunk_id}  {' '.join(marks)}")
    print("\n  说明：能看到每个块是被哪一路、排第几名召回的——这是排查『为什么它排第一』的证据。")


def step3_ask(offline: bool) -> None:
    title("3/4 问答：Agent + 工具 + 引用（这一步花 ¥0.005 左右）")
    if offline:
        print("  [跳过] --offline 模式不调 LLM")
        return

    from app.agent import Agent
    from app import retriever as retr_mod

    agent = Agent(retr_mod.Retriever.load())
    for q in ("2026 年 11 月餐饮花了多少", "PostgreSQL 用的是哪个版本"):
        t0 = time.perf_counter()
        ans = agent.answer(q)
        ms = (time.perf_counter() - t0) * 1000
        print(f"\n  问：{q}")
        print(f"  答：{ans['answer'][:150]}")
        print(
            f"  拒答={ans['refused']}  步数={ans['steps']}  {ms:.0f} ms  "
            f"¥{ans['cost_yuan']:.5f}  工具={[c['tool'] for c in ans['tool_calls']]}"
        )
    print("\n  说明：第一条走账本工具（金额不让模型心算）；"
          "第二条库里只有 SQLite、从没提过 PostgreSQL，应拒答——这是答案层拒答在起作用。")


def step4_numbers() -> None:
    title("4/4 已经跑出来的数字（来自 data/eval/*.json，不是现算的）")
    import json

    b = ROOT / "data" / "eval" / "report-batch2.json"
    m = ROOT / "data" / "eval" / "report-e2e-main.json"
    if b.exists():
        cfg = json.loads(b.read_text(encoding="utf-8"))["configs"]
        rrf = cfg["RRF 融合"]
        n = rrf["n_answerable"]
        print(
            f"  检索层：RRF Recall@5 {rrf['recall5']}/{n} = {rrf['recall5'] / n:.1%}  "
            f"MRR@10 {rrf['mrr_sum'] / n:.3f}  检索 P95 {rrf['p95_ms']:.1f} ms"
        )
    if m.exists():
        s = json.loads(m.read_text(encoding="utf-8"))["summary"]
        print(
            f"  端到端：答案 {s['answer']['passed']}/{s['answer']['n']} = {s['answer']['rate']:.1%}  "
            f"拒答 {s['refusal']['passed']}/{s['refusal']['n']}  "
            f"工具 {s['tool']['passed']}/{s['tool']['n']}"
        )
        print(
            f"  延迟：P50 {s['latency_ms']['p50']:.0f} ms / P95 {s['latency_ms']['p95']:.0f} ms  "
            f"单题 ¥{s['cost_yuan']['mean']:.4f}"
        )
    print("  完整结论与 badcase：report.md")


def main(argv: list[str]) -> int:
    offline = "--offline" in argv
    fast = "--fast" in argv
    print("kb-agent 演示脚本  ——  全程约 30 秒（不含首次建索引的 17 秒向量化）")
    ok = step1_index(fast)
    if not ok:
        return 1
    step2_search()
    step3_ask(offline)
    step4_numbers()
    title("完成。报告在 report.md，讲解要点在 docs/90秒讲解稿.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
