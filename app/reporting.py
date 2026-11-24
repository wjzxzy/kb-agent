"""报告渲染：把评测结果拼成 markdown / 汇总字典。

报告只呈现数字，不改数字。所有比率都带 n 与 Wilson 95% CI——
40 道题的 90% 和 400 道题的 90% 不是一回事，不写 CI 就等于夸大可信度。
"""
from __future__ import annotations

import json
from pathlib import Path

from .metrics import fmt_rate, percentile, wilson


def render(report: dict) -> str:
    """批 2：四行消融表。入参是 evaluate.evaluate() 的整份 report。"""
    head = (
        "| 方案 | Recall@5 | MRR@10 | 拒答正确率 | 误拒 | 检索 P50 | 检索 P95 | 平均上下文 |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for name, r in report["configs"].items():
        lines.append(
            f"| {name} | {fmt_rate(r["recall5"], r["n_answerable"])} "
            f"| {r['mrr_sum'] / max(1, r['n_answerable']):.3f} "
            f"| {fmt_rate(r["refuse_hit"], r["n_should_refuse"])} "
            f"| {r['false_refuse']}/{r['n_answerable']} | {r['p50_ms']:.1f}ms | {r['p95_ms']:.1f}ms "
            f"| {r['avg_context_chars']:.0f} 字 |"
        )
    return head + "\n".join(lines) + "\n"


def _rate(rows: list[dict]) -> dict:
    n = len(rows)
    ok = sum(1 for r in rows if r["passed"])
    lo, hi = wilson(ok, n)
    return {"n": n, "passed": ok, "rate": round(ok / n, 4) if n else 0.0,
            "ci": [round(lo, 4), round(hi, 4)]}


def summarize_e2e(records: list[dict], tools: list[dict], split: str) -> dict:
    answerable = [r for r in records if not r["should_refuse"]]
    refusable = [r for r in records if r["should_refuse"]]
    lat = [r["latency_ms"] for r in records] + [t["latency_ms"] for t in tools]
    cost = sum(r["cost_yuan"] for r in records) + sum(t["cost_yuan"] for t in tools)
    cited = [r for r in answerable if r["passed"] and r["n_citations"] > 0]
    n_all = len(records) + len(tools)
    return {
        "split": split,
        "judge": "关键词组覆盖率（每组同义词命中任一即算，≥60% 且带引用才算答对）",
        "answer": _rate(answerable),
        "refusal": _rate(refusable),
        "tool": _rate(tools),
        "citation_rate": round(len(cited) / len(answerable), 4) if answerable else 0.0,
        "latency_ms": {"p50": round(percentile(lat, 0.50), 1), "p95": round(percentile(lat, 0.95), 1),
                       "max": round(max(lat), 1) if lat else 0},
        "steps": {"mean": round(sum(r["steps"] for r in records) / len(records), 2) if records else 0,
                  "max": max((r["steps"] for r in records), default=0)},
        "cost_yuan": {"total": round(cost, 4), "mean": round(cost / n_all, 5) if n_all else 0},
        "badcases": [r["id"] for r in records if not r["passed"]] + [t["id"] for t in tools if not t["passed"]],
    }


def render_e2e(s: dict) -> str:
    a, r, t = s["answer"], s["refusal"], s["tool"]
    rows = [
        ("答案要点覆盖通过率", fmt_rate(a["passed"], a["n"]), a["ci"], a["n"]),
        ("拒答正确率", fmt_rate(r["passed"], r["n"]), r["ci"], r["n"]),
        ("工具任务成功率", fmt_rate(t["passed"], t["n"]), t["ci"], t["n"]),
        ("通过题的引用率", f"{s['citation_rate']:.1%}", "-", a["n"]),
        ("端到端 P50 / P95", f"{s['latency_ms']['p50']} / {s['latency_ms']['p95']} ms", "-", "-"),
        ("平均步数", f"{s['steps']['mean']}（最大 {s['steps']['max']}）", "-", "-"),
        ("单题成本 / 总成本", f"¥{s['cost_yuan']['mean']} / ¥{s['cost_yuan']['total']}", "-", "-"),
    ]
    out = ["| 指标 | 结果 | Wilson 95% CI | n |", "|---|---|---|---|"]
    for name, value, ci, n in rows:
        out.append(f"| {name} | {value} | {ci} | {n} |")
    if s["badcases"]:
        out.append(f"\n未通过：{', '.join(s['badcases'])}")
    return "\n".join(out)


def save_report(records: list[dict], tools: list[dict], split: str, eval_dir: Path) -> tuple[dict, Path]:
    summary = summarize_e2e(records, tools, split)
    path = eval_dir / f"report-e2e-{split}.json"
    path.write_text(json.dumps({"summary": summary, "records": records, "tools": tools},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, path
