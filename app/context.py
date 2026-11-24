"""把命中的块扩成"可以喂给模型的一段上下文"。

为什么单独一个文件：它是"检索"和"生成"的接缝。
排序归检索管（评测只看排序），上下文归生成管（评测看答案对不对），
两者混在一个函数里时，调 prompt 会不小心改到 Recall@5。
"""
from __future__ import annotations


def build_context(chunks: list[dict], hits: list, by_doc: dict[str, list[int]], expand: bool) -> list[dict]:
    """命中块 + 同文档前后邻块，去重后按 (doc_id, char_start) 排序。"""
    picked: dict[str, dict] = {h.chunk_id: dict(h.chunk, _expanded=False) for h in hits}
    if expand:
        for hit in hits:
            ids = by_doc.get(hit.chunk["doc_id"], [])
            pos = ids.index(hit.idx)
            for nb in (pos - 1, pos + 1):
                if 0 <= nb < len(ids):
                    c = chunks[ids[nb]]
                    if c["chunk_id"] not in picked:
                        picked[c["chunk_id"]] = dict(c, _expanded=True)
    return sorted(picked.values(), key=lambda c: (c["doc_id"], c["char_start"]))


def render_prompt_context(context: list[dict], budget_chars: int) -> str:
    """拼成带编号的上下文块；预算用尽就停，宁可少给也不截断半句话。

    每块带 chunk_id，是为了让模型在答案里引用（must_cite 就靠这个判分）。
    """
    parts: list[str] = []
    used = 0
    for i, c in enumerate(context, start=1):
        block = f"[{i}] {c['chunk_id']}\n路径：{c['section_path']}\n{c['text']}"
        if used + len(block) > budget_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)
