from __future__ import annotations

import json

from app.judge import judge_answer, judge_tool_task


def row(qid: str, **kw) -> dict:
    base = {"id": qid, "question": "q", "should_refuse": False, "must_cite": True}
    return {**base, **kw}


def ans(text: str, *, refused=False, citations=("c#1",)) -> dict:
    return {"answer": text, "refused": refused, "citations": list(citations)}


def test_hits_all_three_groups():
    """B-01 的三组关键词：n 次推理 / 慢贵 / 粗排精排。"""
    text = "全库要跑 O(N) 次推理，太慢也太贵，所以要粗排先召回、再用精排。"
    v = judge_answer(row("B-01"), ans(text))
    assert v["coverage"] == 1.0
    assert v["passed"] is True


def test_partial_coverage_below_threshold_fails():
    text = "全库要跑 O(N) 次推理。"
    v = judge_answer(row("B-01"), ans(text))
    assert v["coverage"] == round(1 / 3, 3)
    assert v["passed"] is False
    assert "缺组" in v["note"]


def test_unrelated_answer_fails():
    """答非所问必须判错：关键词组一个都没命中。"""
    v = judge_answer(row("B-24"), ans("这是关于装饰器的问题，和缓存没关系。"))
    assert v["coverage"] < 0.6
    assert v["passed"] is False


def test_refusal_row_passes_only_when_refused():
    r = row("D-01", should_refuse=True, must_cite=False)
    assert judge_answer(r, ans("资料里没有找到能回答这个问题的内容", refused=True))["passed"] is True
    assert judge_answer(r, ans("版本是 16.2", refused=False))["passed"] is False


def test_answerable_refused_counts_as_wrong():
    v = judge_answer(row("B-01"), ans("资料里没有找到能回答这个问题的内容", refused=True))
    assert v["passed"] is False
    assert v["note"] == "可答题被误拒"


def test_must_cite_required():
    v = judge_answer(row("B-01"), ans("O(N) 次推理太慢太贵，粗排精排", citations=()))
    assert v["passed"] is False
    assert v["note"] == "缺引用"


def test_tool_task_accepts_fuzzy_month():
    task = {"expect_tool": "query_ledger", "expect_args": {"month": "2026-11"}, "expect_in_answer": ["80.5"]}
    got = {
        "answer": "80.5 元",
        "tool_calls": [{"tool": "query_ledger", "args": json.dumps({"action": "summary", "month": "2026年11月"})}],
    }
    assert judge_tool_task(task, got)["passed"] is True


def test_tool_task_fails_on_wrong_value():
    task = {"expect_tool": "calculate", "expect_args": {}, "expect_in_answer": ["161"]}
    got = {"answer": "160", "tool_calls": [{"tool": "calculate", "args": "{}"}]}
    assert judge_tool_task(task, got)["passed"] is False
