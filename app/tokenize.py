"""中文分词与归一化。

为什么不用 jieba 默认模式：默认模式会把"向量检索"切成"向量/检索"没问题，
但把"倒排索引"切成"倒排/索引"时，长词一旦被拆，BM25 的 idf 就不准了。
所以用 lcut_for_search：既出长词，也补出其中的短词，召回优先。
"""
from __future__ import annotations

import re

import jieba

# 关闭 jieba 启动时的日志（它会往 stderr 打"Building prefix dict..."）
jieba.setLogLevel(60)

# 只保留中文、字母、数字；标点、空白、markdown 符号一律不进倒排表
_KEEP = re.compile(r"[\u4e00-\u9fff a-z0-9]+")

# 高频虚词。注意只删真正无区分度的，不要删"没有/不能"这类否定词
STOPWORDS = frozenset(
    """的 了 是 在 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着
    没有 看 好 自己 这 那 它 他 她 们 与 及 或 但 而 被 把 让 从 对 为 以
    什么 怎么 为什么 如何 哪些 哪个 多少 是否 可以 一下 这些 那些""".split()
)


def tokens(text: str) -> list[str]:
    """把一段文本变成检索用的词列表（已去停用词）。"""
    if not text:
        return []
    low = text.lower()
    pieces = _KEEP.findall(low)
    out: list[str] = []
    for piece in pieces:
        for word in jieba.lcut_for_search(piece):
            word = word.strip()
            if not word or word in STOPWORDS:
                continue
            # 单个字符保留汉字（如"栈"），丢掉单个字母/数字噪声
            if len(word) == 1 and word.isascii():
                continue
            out.append(word)
    return out


def matched_terms(query_tokens: list[str], doc_tokens: set[str]) -> int:
    """query 里有多少个不同词真的出现在 doc 中——拒答判断用的信号之一。"""
    return len({t for t in query_tokens if t in doc_tokens})
