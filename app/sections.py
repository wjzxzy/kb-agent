"""Markdown 按标题切节。

为什么不用现成的 splitter：通用切分器不认识"代码块里的 # 不是标题"，
也不保留标题路径；而标题路径是后面 citations 能指回原文的前提。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
FENCE_RE = re.compile(r"^(```|~~~)")


@dataclass
class Section:
    level: int
    path: str  # "父 > 子 > 孙"
    body: str
    start: int  # body 在原文中的字符偏移


def split_sections(text: str, fallback_title: str) -> list[Section]:
    """按 #/##/### 切节；围栏代码块内部的 # 不算标题。"""
    lines = text.split("\n")
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    start_line, start_path, level, is_heading = 0, fallback_title, 0, False
    in_fence = False

    def close(end_line: int) -> None:
        # 有标题时正文从标题下一行开始；首个标题之前的正文（前言）从第 0 行开始
        first = start_line + 1 if is_heading else start_line
        body_start = offsets[first] if first < len(offsets) else len(text)
        body = "\n".join(lines[first:end_line])
        sections.append(Section(level, start_path, body, body_start))

    for i, line in enumerate(lines):
        if FENCE_RE.match(line.lstrip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = HEADING_RE.match(line)
        if not m:
            continue
        close(i)  # 遇到新标题：先关掉上一节
        lvl = len(m.group(1))
        stack = [s for s in stack if s[0] < lvl] + [(lvl, m.group(2).strip())]
        start_line, level, is_heading = i, lvl, True
        start_path = " > ".join(t for _, t in stack)

    close(len(lines))
    return [s for s in sections if s.body.strip()]  # 纯标题节丢弃，避免空 chunk
