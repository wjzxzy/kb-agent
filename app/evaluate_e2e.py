"""端到端评测：真的把 60 道题丢给 Agent（50 道问答 + 10 道工具题），把数字落成 JSON。

和 `evaluate.py` 的分工：
- `evaluate.py` 只测检索层（不花 LLM 的钱，秒级出结果）；
- 本模块测"用户真正体验到的效果"：要花约 ¥0.4、约 5 分钟，所以不放进 pytest。

诚实边界：判分用 `judge.py` 的 3-gram 覆盖率，抓不住同义改写的答案，
所以报告里叫"要点覆盖率 / 通过率"，不叫"准确率"；留出集必须 `--holdout` 单独跑。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config
from .agent import Agent
from .judge import judge_answer, judge_tool_task
from .reporting import render_e2e, save_report
from .retriever import Retriever

EVAL_DIR = config.DATA_DIR / "eval"
QUESTIONS = EVAL_DIR / "questions.jsonl"
TOOL_TASKS = EVAL_DIR / "tool_tasks.jsonl"
HOLDOUT = EVAL_DIR / "holdout.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def run_questions(agent: Agent, rows: list[dict], limit: int = 0) -> list[dict]:
    out = []
    for row in rows[: limit or None]:
        ans = agent.answer(row["question"], trace_id=f"e2e-{row['id']}")
        verdict = judge_answer(row, ans)
        out.append(
            {
                "id": row["id"],
                "type": row["type"],
                "should_refuse": bool(row.get("should_refuse")),
                "passed": verdict["passed"],
                "coverage": verdict["coverage"],
                "refused": verdict["refused"],
                "note": verdict["note"],
                "latency_ms": ans["latency_ms"],
                "steps": ans["steps"],
                "cost_yuan": ans["cost_yuan"],
                "prompt_tokens": ans["prompt_tokens"],
                "completion_tokens": ans["completion_tokens"],
                "n_citations": len(ans["citations"]),
                "answer": ans["answer"][:240],
            }
        )
        flag = "PASS" if verdict["passed"] else "FAIL"
        print(f"  {row['id']:<6} {flag:<4} {verdict['note']}", file=sys.stderr)
    return out


def run_tools(agent: Agent, rows: list[dict]) -> list[dict]:
    out = []
    for task in rows:
        ans = agent.answer(task["question"], trace_id=f"e2e-{task['id']}")
        verdict = judge_tool_task(task, ans)
        out.append({**{"id": task["id"]}, **verdict, "cost_yuan": ans["cost_yuan"],
                    "latency_ms": ans["latency_ms"], "answer": ans["answer"][:160],
                    "tools": [c["tool"] for c in ans["tool_calls"]]})
        flag = "PASS" if verdict["passed"] else "FAIL"
        print(f"  {task['id']:<6} {flag:<4} {verdict['note']}", file=sys.stderr)
    return out


def _seal_ok() -> bool:
    """跑留出集前必须验签：题被改过，它就不再是留出集了。"""
    from scripts.seal_holdout import SEAL, fingerprint

    if not SEAL.exists():
        print("留出集还没盖章，先跑 python scripts/seal_holdout.py")
        return False
    old = json.loads(SEAL.read_text(encoding="utf-8"))
    now = fingerprint(HOLDOUT)
    if old["sha256"] != now["sha256"]:
        print(f"留出集被改过！盖章 {old['sha256'][:16]}… ≠ 当前 {now['sha256'][:16]}…")
        return False
    print(f"[holdout] 指纹一致 {now['sha256'][:16]}… {now['dist']}", file=sys.stderr)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evaluate_e2e")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 道（调试用）")
    ap.add_argument("--holdout", action="store_true", help="跑封存的留出集（会先验签）")
    ap.add_argument("--no-tools", action="store_true", help="跳过 10 道工具题")
    args = ap.parse_args(argv)

    split = "holdout" if args.holdout else "main"
    if args.holdout and not _seal_ok():
        return 1
    rows = read_jsonl(HOLDOUT if args.holdout else QUESTIONS)
    tools = [] if args.no_tools else read_jsonl(TOOL_TASKS)
    print(f"[{split}] 题目 {len(rows)} 条，工具题 {len(tools)} 条", file=sys.stderr)

    retriever = Retriever.load()
    agent = Agent(retriever)
    records = run_questions(agent, rows, args.limit)
    tool_records = run_tools(agent, tools)
    summary, path = save_report(records, tool_records, split, EVAL_DIR)
    print("\n" + render_e2e(summary))
    print(f"\n已写入 {path}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
