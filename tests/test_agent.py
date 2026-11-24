from __future__ import annotations

import json

import pytest

from app import config
from app.agent import Agent
from app.tools import ToolContext


class StubHit:
    chunk = {"chunk_id": "doc#sec#1", "section_path": "测试 > 小节", "text": "检索到的正文"}


class StubResult:
    hits = [StubHit()]
    refused = False
    reason = "ok"
    context = []


class StubRetriever:
    def search(self, query, top_k=5):
        return StubResult()


class ScriptedLLM:
    """按剧本返回：每次 complete 取一条，用来断言主循环的行为。"""

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages, tools):
        self.calls.append([dict(m) for m in messages])
        out = self.script.pop(0)
        return {"content": out.get("content", ""), "tool_calls": out.get("tool_calls", []),
                "prompt_tokens": 100, "completion_tokens": 10}


def test_two_step_tool_then_answer():
    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "search_knowledge_base", "args": json.dumps({"query": "rerank"})}]},
        {"content": "能索引的不能细看，能细看的不能索引 [doc#sec#1]"},
    ])
    a = Agent(StubRetriever(), llm=llm)
    ans = a.answer("rerank 为什么不能全库", write_trace=False)
    assert ans["steps"] == 2
    assert ans["tool_calls"][0]["tool"] == "search_knowledge_base"
    assert ans["citations"] == ["doc#sec#1"]
    assert ans["refused"] is False
    assert ans["cost_yuan"] > 0


def test_refusal_text_detected():
    llm = ScriptedLLM([{"content": config.REFUSAL_TEXT}])
    ans = Agent(StubRetriever(), llm=llm).answer("库外问题", write_trace=False)
    assert ans["refused"] is True
    assert ans["steps"] == 1


def test_step_limit_forces_final_answer():
    """6 步都在调工具时，第 7 次必须强制收口（tools=[]），不能无限循环。"""
    loop = {"tool_calls": [{"id": "x", "name": "calculate", "args": json.dumps({"expression": "1+1"})}]}
    llm = ScriptedLLM([loop] * config.MAX_STEPS + [{"content": "只能答到这里"}])
    ans = Agent(StubRetriever(), llm=llm).answer("死循环测试", write_trace=False)
    assert len(llm.calls) == config.MAX_STEPS + 1
    assert ans["steps"] == config.MAX_STEPS
    assert ans["answer"] == "只能答到这里"
    assert llm.calls[-1] != [] and "上限" in llm.calls[-1][-1]["content"]


def test_tool_error_is_fed_back_to_model():
    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "calculate", "args": json.dumps({"expression": "10/0"})}]},
        {"content": "除零会报错，换个问法"},
    ])
    Agent(StubRetriever(), llm=llm).answer("10/0", write_trace=False)
    tool_msg = [m for m in llm.calls[1] if m["role"] == "tool"][0]
    assert "除数不能为 0" in tool_msg["content"]


def test_trace_written(workdir, monkeypatch):
    monkeypatch.setattr(config, "TRACE_DIR", workdir / "traces")
    llm = ScriptedLLM([{"content": "直接回答"}])
    ans = Agent(StubRetriever(), llm=llm).answer("问题", write_trace=True)
    stored = json.loads((workdir / "traces" / f"{ans['trace_id']}.json").read_text(encoding="utf-8"))
    assert stored["question"] == "问题"


def test_tool_context_is_per_request():
    """两次请求的 ToolContext 不能共享 calls（否则 trace 会串）。"""
    ctx1, ctx2 = ToolContext(StubRetriever()), ToolContext(StubRetriever())
    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "calculate", "args": json.dumps({"expression": "1+1"})}]},
        {"content": "ok"},
        {"content": "ok2"},
    ])
    agent = Agent(StubRetriever(), llm=llm)
    ans1 = agent.answer("q1", write_trace=False)
    ans2 = agent.answer("q2", write_trace=False)
    assert len(ans1["tool_calls"]) == 1
    assert len(ans2["tool_calls"]) == 0
    assert ctx1.calls == []
