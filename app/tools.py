"""三个工具的定义与调度：知识库检索 / 记账查询 / 计算器。

为什么工具定义和实现放一起：function calling 的 schema 就是模型看到的"说明书"，
描述写得含糊，模型就会乱传参（比如把月份写成 11月）。所以每个参数的说明都写成
"格式示例 + 不合法会怎样"，让模型自己一次传对——这比在代码里做容错更有效。

为什么错误也返回而不是抛异常：Agent 的下一步要靠错误信息自我纠正。
把 `month 必须是 YYYY-MM 格式，收到 '11月'` 回喂给模型，它下一次就会传 '2026-11'。
"""
from __future__ import annotations

import json
import time

from . import config
from .calculator import CalcError, calculate
from .ledger import LedgerError, query_ledger

# 模型看到的工具说明书（OpenAI/DeepSeek 的 function calling 格式）
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "在我的私有知识库（学习计划、项目笔记、AI 八股）里检索相关段落。"
            "任何关于「我做过什么 / 计划是什么 / 某个概念怎么理解」的问题都先用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索词，用用户原话或同义改写，不要加引号"},
                    "top_k": {"type": "integer", "description": "返回几块，默认 5，最大 8"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_ledger",
            "description": "查询记账本里的消费记录（按月汇总、总额、明细）。"
            "注意：问的是「知识库里的计划/概念」时不要用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["summary", "total", "records"]},
                    "month": {"type": "string", "description": "月份，格式必须是 YYYY-MM，例如 2026-11；不填表示全部"},
                    "category": {"type": "string", "description": "分类，例如 餐饮/交通/学习/房租"},
                    "limit": {"type": "integer", "description": "records 时返回多少条，最大 20"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "算纯算术表达式（+ - * / // % ** 和括号）。需要把几个数加起来、算比例、算倍数时用。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "例如 (32.5+48)*2 或 1200/3"}},
                "required": ["expression"],
            },
        },
    },
]

TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]


class ToolContext:
    """一次请求内共享的检索器与运行记录（工具调用明细要进 trace）。"""

    def __init__(self, retriever) -> None:
        self.retriever = retriever
        self.calls: list[dict] = []
        self.chunks: dict[str, dict] = {}  # 本请求里出现过的 chunk，用于引用校验


def _run_search(ctx: ToolContext, args: dict) -> dict:
    query = str(args.get("query", "")).strip()
    if not query:
        raise ValueError("query 不能为空")
    top_k = max(1, min(int(args.get("top_k") or config.TOP_K), 8))
    result = ctx.retriever.search(query, top_k=top_k)
    for hit in result.hits:
        ctx.chunks[hit.chunk["chunk_id"]] = hit.chunk
    return {
        "refused": result.refused,
        "reason": result.reason,
        "hits": [
            {
                "chunk_id": h.chunk["chunk_id"],
                "section": h.chunk["section_path"],
                "text": h.chunk["text"][:600],
            }
            for h in result.hits
        ],
    }


def dispatch(ctx: ToolContext, name: str, raw_args: str) -> tuple[bool, str]:
    """执行一次工具调用。返回 (是否成功, 给模型看的文本结果)。"""
    started = time.perf_counter()
    ok, payload = True, {}
    try:
        if name not in TOOL_NAMES:
            raise ValueError(f"没有这个工具：{name}，可用的是 {TOOL_NAMES}")
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"参数不是合法 JSON：{exc.msg}") from exc
        if not isinstance(args, dict):
            raise ValueError("参数必须是 JSON 对象")
        if name == "search_knowledge_base":
            payload = _run_search(ctx, args)
        elif name == "query_ledger":
            payload = query_ledger(
                str(args.get("action", "")),
                str(args.get("month", "")),
                str(args.get("category", "")),
                int(args.get("limit") or 10),
            )
        else:
            text = str(args.get("expression", ""))
            payload = {"expression": text, "value": calculate(text)}
    except (ValueError, CalcError, LedgerError) as exc:
        ok, payload = False, {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - 工具挂了也要让模型知道，而不是整轮崩掉
        ok, payload = False, {"error": f"工具内部错误：{type(exc).__name__} {str(exc)[:80]}"}

    text = json.dumps(payload, ensure_ascii=False)
    ctx.calls.append(
        {"tool": name, "args": raw_args, "ok": ok, "ms": round((time.perf_counter() - started) * 1000, 1)}
    )
    return ok, text[:4000]  # 截断：防止一次检索把上下文预算吃光
