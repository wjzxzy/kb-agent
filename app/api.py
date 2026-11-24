"""HTTP 接口：把 Agent 包成 `POST /ask`，让别人（或前端）能直接问。

为什么接口层这么薄：这里不做任何业务判断——检索、工具、拒答全在 Agent 里。
接口只负责三件事：参数校验、把 dict 转成响应模型、把异常翻译成 HTTP 状态码。
这样出问题时只有一处要查：如果 `/ask` 的结果和 CLI 不一致，那就是序列化的问题，
不可能是"接口里又写了一套逻辑"。
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import Agent, LLMError
from .retriever import Retriever

app = FastAPI(title="kb-agent", version="0.3.0", description="私有知识库问答 Agent")

_state: dict = {}


def get_agent() -> Agent:
    """懒加载：起服务不加载模型，第一次请求才加载（冷启动约 1.5s）。"""
    if "agent" not in _state:
        retriever = Retriever.load()
        _state["retriever"] = retriever
        _state["agent"] = Agent(retriever)
    return _state["agent"]


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=500, description="用户问题")
    top_k: int = Field(default=5, ge=1, le=8, description="检索返回的 chunk 数")


class AskOut(BaseModel):
    trace_id: str
    answer: str
    refused: bool
    citations: list[str]
    steps: int
    tool_calls: list[dict]
    latency_ms: float
    cost_yuan: float


@app.get("/health")
def health() -> dict:
    retriever = _state.get("retriever")
    return {"status": "ok", "chunks": len(retriever.chunks) if retriever else None}


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn) -> AskOut:
    try:
        agent = get_agent()
    except Exception as exc:  # noqa: BLE001 - 加载失败（缺索引/缺 key）统一报 503
        raise HTTPException(status_code=503, detail=f"服务未就绪：{type(exc).__name__}: {exc}") from exc
    try:
        ans = agent.answer(body.question)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=f"模型调用失败：{exc}") from exc
    return AskOut(
        trace_id=ans["trace_id"],
        answer=ans["answer"],
        refused=ans["refused"],
        citations=ans["citations"],
        steps=ans["steps"],
        tool_calls=ans["tool_calls"],
        latency_ms=ans["latency_ms"],
        cost_yuan=ans["cost_yuan"],
    )
