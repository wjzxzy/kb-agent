"""把 questions.jsonl 渲染成人能审的 markdown（审题用，不参与评测）。

用法：python scripts/render_eval.py > data/eval/题库总览.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "eval" / "questions.jsonl"
TITLES = {
    "B": "B · 概念问答（28）——覆盖 AI 应用 + Python 基础",
    "C": "C · 跨节组合（12）——需要两份文档拼证据",
    "D": "D · 应拒答（10）——测拒答阈值",
}


def main() -> None:
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("# 评测题库总览（50 条）\n")
    print("> 本文件由 `scripts/render_eval.py` 生成，改题请改 `questions.jsonl` 再重新生成。\n")
    cur = None
    for q in rows:
        t = q["type"]
        if t != cur:
            cur = t
            print(f"\n## {TITLES.get(t, t)}\n")
        print(f"**{q['id']}**（{q['difficulty']}）{q['question']}\n")
        print(f"- 答案要点：{'；'.join(q['answer_points'])}")
        if q["gold"]:
            for g in q["gold"]:
                print(f"- 金标：`{g['doc_id']}` › {g['section']} › “{g['anchor']}”")
        else:
            print("- 金标：无（应拒答）")
        print()


if __name__ == "__main__":
    main()
