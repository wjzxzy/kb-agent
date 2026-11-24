"""判分器：关键词组判分，不调 LLM、不算相似度。

为什么不继续用语义相似度：实测 bge-small 上，"B-01 的要点 vs B-02 的答案"最高能到 0.78——
两道题讲的是同一件事的两面，语义分数区分不开"答对了"和"答了隔壁那道题"。
关键词组虽然笨，但每一组的依据都能被人工核对，而且数字类事实（80.5、26 个测试）
只能靠原文命中，语义像不算对。

规则：每题 `answer_keys.json` 给 2~5 组同义词；答案命中某组任意一个词，这组算过了；
覆盖率 ≥ 0.6 且（若 must_cite）带引用，才算答对。覆盖率仍叫"要点覆盖率"，不叫准确率。
局限（写进报告）：同义但没预料到的说法会漏判；否定句会被判成覆盖。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

PASS_THRESHOLD = 0.6
_STRIP = re.compile(r"[^\u4e00-\u9fff a-z0-9.()/+-]+")
_KEYS_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "answer_keys.json"


def _norm(text: str) -> str:
    return _STRIP.sub("", (text or "").lower().replace(" ", ""))


@lru_cache(maxsize=1)
def load_keys() -> dict[str, list[list[str]]]:
    if not _KEYS_PATH.exists():
        return {}
    raw = json.loads(_KEYS_PATH.read_text(encoding="utf-8"))
    return {qid: [[_norm(a) for a in alts] for alts in groups] for qid, groups in raw.items()}


def group_hit(alts: list[str], answer_norm: str) -> bool:
    return any(a and a in answer_norm for a in alts)


def judge_answer(row: dict, answer: dict) -> dict:
    """一条问答题的判分明细（纯字符串规则）。"""
    text = answer.get("answer", "")
    refused = bool(answer.get("refused"))

    if row.get("should_refuse"):
        return {"passed": refused, "coverage": None, "refused": refused,
                "note": "应拒答且拒了" if refused else "应拒答但没拒"}
    if refused:
        return {"passed": False, "coverage": 0.0, "refused": True, "note": "可答题被误拒"}

    groups = load_keys().get(row["id"])
    if not groups:
        # 留出集没有定制关键词（也不能现场加，那就是拿留出集调判分器）：
        # 退回"要点 3-gram 覆盖率"，同一规则对所有题一视同仁，偏保守。
        points = row.get("answer_points") or []
        if not points:
            return {"passed": False, "coverage": 0.0, "refused": False, "note": "无判分依据"}
        norm = _norm(text)
        got = {norm[i : i + 3] for i in range(max(0, len(norm) - 2))}
        covered = 0
        for pt in points:
            want = _norm(pt)
            grams = {want[i : i + 3] for i in range(max(0, len(want) - 2))}
            if grams and len(grams & got) / len(grams) >= 0.5:
                covered += 1
        coverage = round(covered / len(points), 3)
        citation_ok = bool(answer.get("citations")) or not row.get("must_cite")
        return {"passed": coverage >= PASS_THRESHOLD and citation_ok, "coverage": coverage,
                "refused": False, "note": f"通用覆盖率 {coverage:.0%}（无定制关键词）"}

    norm = _norm(text)
    hits = [i for i, g in enumerate(groups) if group_hit(g, norm)]
    coverage = round(len(hits) / len(groups), 3)
    citation_ok = bool(answer.get("citations")) or not row.get("must_cite")
    passed = coverage >= PASS_THRESHOLD and citation_ok
    if passed:
        note = "通过"
    elif not citation_ok:
        note = "缺引用"
    else:
        miss = [i for i in range(len(groups)) if i not in hits]
        note = f"要点只覆盖 {coverage:.0%}（缺组 {miss}）"
    return {"passed": passed, "coverage": coverage, "refused": False, "note": note}


def _arg_match(want, got) -> bool:
    """参数比对：数字序列相同就算对（2026年11月 ≈ 2026-11），否则退回子串比较。"""
    w, g = str(want).strip().lower(), str(got).strip().lower()
    wd, gd = re.findall(r"\d+", w), re.findall(r"\d+", g)
    if wd:
        return wd == gd
    return w in g


def judge_tool_task(task: dict, answer: dict) -> dict:
    """工具题：工具名对不对、必填参数对不对、最终答案里有没有期望值。"""
    calls = answer.get("tool_calls") or []
    used = [c for c in calls if c.get("tool") == task["expect_tool"]]
    args_ok = False
    for c in used:
        try:
            args = json.loads(c.get("args") or "{}")
        except json.JSONDecodeError:
            continue
        if all(_arg_match(v, args.get(k, "")) for k, v in task.get("expect_args", {}).items()):
            args_ok = True
            break
    name_ok = bool(used)
    value_ok = all(str(v) in answer.get("answer", "") for v in task.get("expect_in_answer", []))
    ok = name_ok and args_ok and value_ok
    return {"passed": ok, "tool_ok": name_ok, "args_ok": args_ok, "value_ok": value_ok,
            "note": "" if ok else f"tool={name_ok} args={args_ok} value={value_ok}"}
