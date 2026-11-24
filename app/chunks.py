"""把一个 section 装成若干 chunk。

两条硬规则：
1. 代码块和表格是原子单位，绝不被切开——劈开的函数对 LLM 是纯噪声；
2. 相邻 chunk 之间留重叠，重叠必须是上一块的原文后缀，且偏移要跟着回推，
   否则 char_start 指错位置，引用就会指到隔壁段落。
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import config
from .sections import FENCE_RE, Section


@dataclass
class Block:
    """段落级原子块：代码块、表格整块保留，其余以空行分段。"""

    text: str
    start: int  # 在所属 section body 中的字符偏移


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section_path: str
    seq: int
    text: str
    char_start: int
    char_end: int
    n_chars: int
    has_code: bool = field(default=False)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def to_blocks(body: str) -> list[Block]:
    """空行分段；围栏代码块、连续表格行各自整体成块。"""
    blocks: list[Block] = []
    cur: list[str] = []
    cur_start, pos, in_fence = 0, 0, False

    def flush() -> None:
        nonlocal cur
        text = "\n".join(cur).strip("\n")
        if text.strip():
            blocks.append(Block(text, cur_start))
        cur = []

    for line in body.split("\n"):
        fence = FENCE_RE.match(line.lstrip())
        if in_fence:  # 代码块内部不做任何切分，关闭标记也留在块里
            cur.append(line)
            if fence:
                in_fence = False
        elif fence:
            flush()
            cur_start, in_fence = pos, True
            cur.append(line)
        elif not line.strip():
            flush()
        elif line.lstrip().startswith("|"):
            if cur and not cur[-1].lstrip().startswith("|"):
                flush()
            if not cur:
                cur_start = pos
            cur.append(line)
        else:
            if cur and cur[-1].lstrip().startswith("|"):
                flush()
            if not cur:
                cur_start = pos
            cur.append(line)
        pos += len(line) + 1
    flush()
    return blocks


def overlap_tail(text: str) -> str:
    """取上一块尾部做重叠；尾部在代码块内或太短就放弃重叠。"""
    if text.count("```") % 2 == 1:
        return ""
    tail = text[-config.CHUNK_OVERLAP_CHARS :]
    cut = max(tail.rfind("。"), tail.rfind("\n"), tail.rfind("；"))
    tail = (tail[cut + 1 :] if cut >= 0 else tail).strip()
    return tail if len(tail) >= 20 else ""


def chunk_section(sec: Section, doc_id: str, seq_start: int) -> list[Chunk]:
    blocks = to_blocks(sec.body)
    if not blocks:
        return []
    pieces: list[tuple[str, int]] = []  # (chunk 正文, 在 body 中的起始偏移)
    cur, cur_start, cur_len = "", 0, 0
    for blk in blocks:
        candidate = f"{cur}\n\n{blk.text}" if cur else blk.text
        if not cur:
            cur, cur_start, cur_len = candidate, blk.start, len(candidate)
        elif len(candidate) <= config.CHUNK_TARGET_CHARS:
            cur, cur_len = candidate, len(candidate)
        elif cur_len < config.CHUNK_MIN_CHARS and len(candidate) <= config.CHUNK_MAX_CHARS:
            cur, cur_len = candidate, len(candidate)  # 宁可超目标也不留碎块
        else:
            pieces.append((cur, cur_start))
            prev_end = cur_start + len(cur)
            tail = overlap_tail(cur)
            if tail:  # 重叠部分是上一块的原文后缀，起点必须回推，否则引用会错位
                cur, cur_start = f"{tail}\n\n{blk.text}", prev_end - len(tail)
            else:
                cur, cur_start = blk.text, blk.start
            cur_len = len(cur)
    if cur.strip():
        pieces.append((cur, cur_start))

    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "-", sec.path)[:40].strip("-") or "sec"
    chunks = []
    for i, (body, off) in enumerate(pieces):
        text = f"{sec.path}\n\n{body}"  # 标题路径拼进正文，向量才"知道"这段在讲什么
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{slug}#{seq_start + i}",
                doc_id=doc_id,
                section_path=sec.path,
                seq=seq_start + i,
                text=text,
                char_start=sec.start + off,
                char_end=sec.start + off + len(body),
                n_chars=len(text),
                has_code="```" in body,
            )
        )
    return chunks
