"""命令行入口。批 2 有 ingest / search / eval；ask 与 serve 在批 3 补上。"""

from __future__ import annotations

import argparse
import sys


from . import config, index as index_mod


def cmd_ingest(args: argparse.Namespace) -> int:
    from . import embed as embed_mod

    embedder = None if not args.hash else embed_mod.HashingEmbedder()
    stats = index_mod.build_index(args.corpus, embedder=embedder)

    flag = " ⚠️ 降级" if stats["degraded"] else ""
    print(f"文档数      : {stats['n_docs']}")
    print(f"chunk 数    : {stats['n_chunks']}")
    print(f"平均长度    : {stats['avg_chars']} 字（min {stats['min_chars']} / max {stats['max_chars']}）")
    print(f"切分耗时    : {stats['t_ingest']}s")
    print(f"向量化耗时  : {stats['t_embed']}s")
    print(f"索引总耗时  : {stats['t_total']}s")
    print(f"向量维度    : {stats['dim']}")
    print(f"嵌入模型    : {stats['embedding_model']}{flag}")
    print(f"索引位置    : {config.CHUNKS_PATH} / {config.VECTORS_PATH}")

    if args.show:
        loaded = index_mod.load_index()
        print(f"\n--- 抽样 {args.show} 个 chunk（人工检查标题路径与代码块）---")
        step = max(1, len(loaded.chunks) // args.show)
        for chunk in loaded.chunks[::step][: args.show]:
            head = chunk["text"][:300].replace("\n", " ⏎ ")
            print(f"\n[{chunk['chunk_id']}] {chunk['n_chars']}字 code={chunk['has_code']}")
            print(f"  {head}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    from .retriever import Retriever

    retriever = Retriever.load()
    result = retriever.search(args.query, top_k=args.top_k)
    mode = "降级 hashing" if retriever.index.meta.get("degraded") else retriever.index.meta["embedding_model"]
    print(f"查询: {args.query}   (嵌入: {mode})")

    if result.refused:
        print(f"\n⛔ 拒答：{result.reason}")
        return 0

    print(f"\n命中 {len(result.hits)} 块：")
    for hit in result.hits:
        c = hit.chunk
        marks = []
        if hit.bm25_rank:
            marks.append(f"BM25#{hit.bm25_rank}")
        if hit.dense_rank:
            marks.append(f"向量#{hit.dense_rank}")
        print(f"\n[{hit.rrf_rank}] {c['chunk_id']}  ({c['n_chars']}字)  {' '.join(marks)}")
        print(f"    路径: {c['section_path']}")
        print(f"    正文: {c['text'][:160].replace(chr(10), ' ⏎ ')}")

    extra = len(result.context) - len(result.hits)
    print(f"\n上下文共 {len(result.context)} 块（其中 {extra} 块是邻接扩展，不参与排序）")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from . import evaluate

    return evaluate.main([str(args.limit)] if args.limit else [])


def _make_agent():
    from . import retriever as retr_mod
    from .agent import Agent

    return Agent(retr_mod.Retriever.load())


def cmd_ask(args: argparse.Namespace) -> int:
    import json as json_mod

    try:
        agent = _make_agent()
    except FileNotFoundError:
        print("索引不存在，先跑: python -m app.cli ingest corpus")
        return 2

    ans = agent.answer(args.question)
    if args.json:
        print(json_mod.dumps(ans, ensure_ascii=False, indent=2))
        return 0

    print(f"\n问题: {ans['question']}")
    print(f"\n回答: {ans['answer']}")
    print(f"\n拒答: {'是' if ans['refused'] else '否'}   步数: {ans['steps']}   "
          f"耗时: {ans['latency_ms']:.0f} ms   成本: ¥{ans['cost_yuan']:.5f}")
    if ans["citations"]:
        print("引用:")
        for cid in ans["citations"]:
            print(f"  - {cid}")
    if ans["tool_calls"]:
        print("工具调用:")
        for c in ans["tool_calls"]:
            print(f"  - {c['tool']}({json_mod.dumps(c['args'], ensure_ascii=False)}) "
                  f"{'ok' if c['ok'] else 'error'}  {c['ms']}ms")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # 中文控制台不乱码

    parser = argparse.ArgumentParser(prog="app.cli", description="私有知识库问答 Agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="建索引")
    p_ingest.add_argument("corpus", nargs="?", default=str(config.CORPUS_DIR))
    p_ingest.add_argument("--hash", action="store_true", help="跳过真模型，用哈希向量（离线自检用）")
    p_ingest.add_argument("--show", type=int, default=0, help="抽样打印 N 个 chunk")
    p_ingest.set_defaults(func=cmd_ingest)

    p_search = sub.add_parser("search", help="检索（只看召回，不调模型）")
    p_search.add_argument("query")
    p_search.add_argument("-k", "--top-k", type=int, default=config.TOP_K)
    p_search.set_defaults(func=cmd_search)

    p_eval = sub.add_parser("eval", help="跑四行消融的检索评测")
    p_eval.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试用）")
    p_eval.set_defaults(func=cmd_eval)

    p_ask = sub.add_parser("ask", help="问一句（Agent + 工具 + 引用，会调 LLM）")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", "--top-k", type=int, default=config.TOP_K)
    p_ask.add_argument("--json", action="store_true", help="输出 JSON（含 trace_id）")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
