"""评测指标的小工具函数。

为什么单拎一个文件：这些函数要能被单元测试直接验证，
而"跑评测"那部分依赖真实索引，测试起来重得多。
"""
from __future__ import annotations

import math


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 区间：小样本比例不做这个，数字就没法信。

    50 条题里 40 条答对，点估计 80%，但 95% 置信区间是 [67%, 89%]——
    面试官问"你就测了 50 条？"，这就是能拿出来的回答。
    """
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def recall_at_k(gold: set[str], ranked: list[str], k: int) -> float:
    """前 k 个结果里有没有命中任一金标块（0 或 1，再平均）。"""
    return 1.0 if gold & set(ranked[:k]) else 0.0


def reciprocal_rank(gold: set[str], ranked: list[str], k: int = 10) -> float:
    """第一个金标块排在第几名；没进前 k 记 0。"""
    for rank, cid in enumerate(ranked[:k], start=1):
        if cid in gold:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], p: float) -> float:
    """线性插值分位数，避免 numpy 依赖（评测也要能在裸环境跑）。"""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * p
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def fmt_rate(hits: int, n: int) -> str:
    """把 3/4 这种比例格式化成 "75.0% (3/4) [52%, 90%]" 的样式。"""
    if n == 0:
        return "n/a"
    lo, hi = wilson(hits, n)
    return f"{(hits / n) * 100:5.1f}% ({hits}/{n}) [{lo * 100:.0f}%, {hi * 100:.0f}%]"
