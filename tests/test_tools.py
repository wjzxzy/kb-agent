from __future__ import annotations

import json

import pytest

from app import config, ledger
from app.tools import TOOL_NAMES, ToolContext, dispatch


class StubHit:
    def __init__(self, cid: str, text: str):
        self.chunk = {"chunk_id": cid, "section_path": "测试 > 小节", "text": text}


class StubResult:
    def __init__(self, hits, refused=False, reason=""):
        self.hits = hits
        self.refused = refused
        self.reason = reason


class StubRetriever:
    def __init__(self):
        self.queries: list[str] = []

    def search(self, query, top_k=5):
        self.queries.append(query)
        return StubResult([StubHit("doc#sec#1", "命中内容")], refused=False, reason="ok")


@pytest.fixture()
def ctx(workdir, monkeypatch):
    monkeypatch.setattr(config, "LEDGER_DB", workdir / "t.db")
    monkeypatch.setattr(config, "LEDGER_BASE_URL", "")
    ledger.ensure_demo_db()
    return ToolContext(StubRetriever())


def test_three_tools_registered():
    assert TOOL_NAMES == ["search_knowledge_base", "query_ledger", "calculate"]


def test_search_returns_chunks_and_records_them(ctx):
    ok, text = dispatch(ctx, "search_knowledge_base", json.dumps({"query": "rerank"}))
    assert ok
    payload = json.loads(text)
    assert payload["hits"][0]["chunk_id"] == "doc#sec#1"
    assert "doc#sec#1" in ctx.chunks
    assert ctx.calls[-1]["ok"] is True


def test_bad_json_returns_error_not_raise(ctx):
    ok, text = dispatch(ctx, "calculate", "{不是 json}")
    assert not ok
    assert "JSON" in text


def test_unknown_tool_lists_available(ctx):
    ok, text = dispatch(ctx, "query_weather", "{}")
    assert not ok
    assert "search_knowledge_base" in text


def test_ledger_error_hint_reaches_model(ctx):
    ok, text = dispatch(ctx, "query_ledger", json.dumps({"action": "summary", "month": "11月"}))
    assert not ok
    assert "YYYY-MM" in text


def test_calculate_success(ctx):
    ok, text = dispatch(ctx, "calculate", json.dumps({"expression": "(32.5+48)*2"}))
    assert ok
    assert json.loads(text)["value"] == 161.0


def test_calls_are_logged_with_ms(ctx):
    dispatch(ctx, "calculate", json.dumps({"expression": "1+1"}))
    assert set(ctx.calls[-1]) == {"tool", "args", "ok", "ms"}
