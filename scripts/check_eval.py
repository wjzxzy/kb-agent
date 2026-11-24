"""评测集自检：题目结构 + 金标锚点能否在索引里定位。

为什么要有这一步：Recall@5 的算法是"锚点所在 chunk 有没有进 top-5"。
如果锚点根本匹配不到 chunk，或匹配到 30 个 chunk，这条题就不是在测检索，
而是在测运气。所以出完题先跑这个，红了就不许进评测阶段。

用法：python scripts/check_eval.py [questions.jsonl] [chunks.jsonl]
     文件名里带 holdout 就按留出集的 6/2/2 分布校验。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows 控制台默认 GBK

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_Q = ROOT / "data" / "eval" / "questions.jsonl"
DEFAULT_C = ROOT / "data" / "index" / "chunks.jsonl"
EXPS = {"questions": {"B": 28, "C": 12, "D": 10}, "holdout": {"B": 6, "C": 2, "D": 2}}
MAX_HITS = 3  # 一个锚点最多允许命中几个块，超过说明锚点选得太泛


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path.name}:{lineno} JSON 解析失败: {e}")
    return rows


def check_shape(qs: list[dict], expect: dict[str, int]) -> list[str]:
    errs = []
    ids = [q.get("id") for q in qs]
    dup = [i for i, n in Counter(ids).items() if n > 1]
    if dup:
        errs.append(f"id 重复: {dup}")
    for q in qs:
        qid = q.get("id", "<无 id>")
        if q.get("type") not in expect:
            errs.append(f"{qid}: type 非法 {q.get('type')!r}")
        for field in ("question", "answer_points", "must_cite", "should_refuse", "judge"):
            if field not in q:
                errs.append(f"{qid}: 缺字段 {field}")
        if q.get("should_refuse"):
            if q.get("gold"):
                errs.append(f"{qid}: 拒答题不该有 gold")
        elif not q.get("gold"):
            errs.append(f"{qid}: 可答题缺 gold")
        if not q.get("question", "").strip():
            errs.append(f"{qid}: 题干为空")
    return errs


def check_gold(qs: list[dict], chunks: list[dict]) -> tuple[list[str], list[str]]:
    """返回 (错误, 提示)。锚点必须能命中同一 doc 的 1~MAX_HITS 个块。"""
    errs: list[str] = []
    notes: list[str] = []
    for q in qs:
        qid = q.get("id", "?")
        for g in q.get("gold", []):
            doc, anchor, sec = g.get("doc_id"), g.get("anchor"), g.get("section", "")
            if not doc or not anchor:
                errs.append(f"{qid}: gold 缺 doc_id/anchor")
                continue
            hits = [c for c in chunks if c["doc_id"] == doc and anchor in c["text"]]
            if not hits:
                errs.append(f"{qid}: 锚点找不到 -> {doc} :: {anchor!r}")
                continue
            if len(hits) > MAX_HITS:
                errs.append(f"{qid}: 锚点太泛，命中 {len(hits)} 块 -> {anchor!r}")
                continue
            if sec and not any(sec in c["section_path"] for c in hits):
                errs.append(
                    f"{qid}: section 对不上 {sec!r}；实际 "
                    + " / ".join(c["section_path"] for c in hits[:2])
                )
                continue
            if len(hits) > 1:
                notes.append(f"{qid}: 锚点命中 {len(hits)} 块（可接受，Recall@5 按任意命中算）")
    return errs, notes


def main() -> int:
    qpath = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_Q
    cpath = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_C
    qs = load_jsonl(qpath)
    chunks = load_jsonl(cpath)
    expect = EXPS["holdout"] if "holdout" in qpath.stem else EXPS["questions"]

    errs = check_shape(qs, expect)
    dist = Counter(q.get("type") for q in qs)
    print(f"题目总数 : {len(qs)}  (期望 {sum(expect.values())})")
    print("题型分布 : " + ", ".join(f"{k}={dist.get(k, 0)}" for k in expect))
    for k, want in expect.items():
        if dist.get(k, 0) != want:
            errs.append(f"题型 {k} 数量 {dist.get(k, 0)}，期望 {want}")

    gold_errs, notes = check_gold(qs, chunks)
    errs += gold_errs
    print(f"锚点校验 : {sum(len(q.get('gold') or []) for q in qs)} 条金标，{len(gold_errs)} 条失败")
    print(f"拒答题   : {dist.get('D', 0)} 条（无 gold，按 refusal 判分）")

    if notes:
        print("\n提示:")
        for n in notes:
            print("  -", n)
    if errs:
        print(f"\n❌ {len(errs)} 个问题:")
        for e in errs:
            print("  -", e)
        return 1
    print("\n✅ 评测集自检通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
