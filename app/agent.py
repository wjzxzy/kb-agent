"""Agent 主循环：function calling + 最多 6 步 + 答案层拒答。

为什么不是 ReAct 文本解析：模型返回的 `Action: xxx` 是自由文本，格式一抖就要写正则兜底，
而且没有参数校验。function calling 由 API 保证 JSON 结构，参数错误还能靠错误信息自纠。
为什么必须有步数上限：模型会反复调同一个工具（实测过 3 次搜同一个词），
没有上限时它能把一次请求拖到 30 秒、烧掉几万 token。上限 + 达到上限后强制收口，
是"能算清成本"和"能算清延迟"的前提。
"""
from __future__ import annotations

import json
import time
import uuid

from . import config
from .tools import ToolContext, dispatch

SYSTEM_PROMPT = """你是用户私有知识库的问答助手。规则：
1. 先调用 search_knowledge_base 检索，再基于检索到的原文回答；不要凭记忆编造。
2. 回答里引用原文时必须带上 chunk_id，格式如 [07-AI应用八股#…-60-秒版#6]。
3. 如果检索结果与问题无关，或 refused 为 true，就只回复这一句：{refusal}
4. 涉及消费金额用 query_ledger，涉及算术用 calculate，不要自己心算。
5. 回答控制在 5 句话内，先给结论，再给依据。
""".format(refusal=config.REFUSAL_TEXT)


class LLMError(RuntimeError):
    """模型调用失败（没有 key、超时、额度不足）。"""


class LLMClient:
    """DeepSeek 的最小封装：只暴露 Agent 需要的一个方法，方便测试注入假模型。"""

    def __init__(self) -> None:
        if not config.LLM_API_KEY:
            raise LLMError("没有 DEEPSEEK_API_KEY：请在 kb-agent/.env 里配置")
        from openai import OpenAI

        self._client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL)

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=messages,
                tools=tools,
                temperature=config.LLM_TEMPERATURE,
                max_tokens=config.LLM_MAX_TOKENS,
            )
        except Exception as exc:  # noqa: BLE001 - 网络/额度错误统一转成可读信息
            raise LLMError(f"{type(exc).__name__}: {str(exc)[:120]}") from exc
        msg = resp.choices[0].message
        usage = getattr(resp, "usage", None)
        return {
            "content": msg.content or "",
            "tool_calls": [
                {"id": c.id, "name": c.function.name, "args": c.function.arguments} for c in (msg.tool_calls or [])
            ],
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        }


class Answer(dict):
    """一次问答的完整结果（dict 便于直接 json 序列化给 API 用）。"""


def _cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        prompt_tokens / 1_000_000 * config.PRICE_INPUT_PER_M
        + completion_tokens / 1_000_000 * config.PRICE_OUTPUT_PER_M
    )


class Agent:
    def __init__(self, retriever, llm=None) -> None:
        self._retriever = retriever
        self._llm = llm or LLMClient()

    def answer(self, question: str, trace_id: str | None = None, write_trace: bool = True) -> Answer:
        from app.tools import TOOL_SCHEMAS

        started = time.perf_counter()
        trace_id = trace_id or uuid.uuid4().hex[:12]
        ctx = ToolContext(self._retriever)
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        prompt_tokens = completion_tokens = 0
        steps = 0
        for steps in range(1, config.MAX_STEPS + 1):
            out = self._llm.complete(messages, TOOL_SCHEMAS)
            prompt_tokens += out["prompt_tokens"]
            completion_tokens += out["completion_tokens"]
            if not out["tool_calls"]:
                messages.append({"role": "assistant", "content": out["content"]})
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": out["content"] or "",
                    "tool_calls": [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": c["args"]}}
                        for c in out["tool_calls"]
                    ],
                }
            )
            for call in out["tool_calls"]:
                ok, text = dispatch(ctx, call["name"], call["args"])
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
        else:
            # 用完步数还在调工具：强制收口，把已检索到的内容交给模型总结
            messages.append({"role": "user", "content": "已达到工具调用上限，请只用上面已有信息回答，找不到就说没有。"})
            out = self._llm.complete(messages, [])
            prompt_tokens += out["prompt_tokens"]
            completion_tokens += out["completion_tokens"]
            messages.append({"role": "assistant", "content": out["content"]})

        text = out["content"].strip()
        refused = config.REFUSAL_TEXT in text
        citations = [cid for cid in ctx.chunks if cid in text]
        answer = Answer(
            trace_id=trace_id,
            question=question,
            answer=text,
            refused=refused,
            citations=citations,
            steps=steps,
            tool_calls=ctx.calls,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_yuan=round(_cost(prompt_tokens, completion_tokens), 6),
        )
        if write_trace:
            _write_trace(answer)
        return answer


def _write_trace(answer: dict) -> None:
    config.TRACE_DIR.mkdir(parents=True, exist_ok=True)
    with (config.TRACE_DIR / f"{answer['trace_id']}.json").open("w", encoding="utf-8") as f:
        json.dump(answer, f, ensure_ascii=False, indent=2)
