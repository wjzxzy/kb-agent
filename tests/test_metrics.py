"""指标函数的单元测试。

这些函数一旦算错，report.md 里的数字全是错的，而且错得很像对的
（Wilson 区间写错也还是个小范围），所以必须单独钉死。
"""
from __future__ import annotations

import pytest

from app.metrics import fmt_rate, percentile, recall_at_k, reciprocal_rank, wilson


def test_wilson_interval_brackets_point_estimate():
    lo, hi = wilson(40, 50)
    assert lo < 0.8 < hi
    assert 0.66 < lo < 0.70  # 教科书值：40/50 的 95% 区间约 [0.67, 0.89]
    assert 0.87 < hi < 0.91


def test_wilson_handles_degenerate_cases():
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35  # 0/10 也还有 28% 的上界，不能报"0%"
    lo, hi = wilson(10, 10)
    assert lo > 0.6 and hi == 1.0


def test_recall_at_k_counts_any_gold_hit():
    assert recall_at_k({"a", "b"}, ["x", "a"], 5) == 1.0
    assert recall_at_k({"a"}, ["x", "y", "z"], 5) == 0.0
    assert recall_at_k({"a"}, ["x", "a"], 1) == 0.0  # k 截断要生效


def test_reciprocal_rank_uses_first_gold_position():
    assert reciprocal_rank({"a"}, ["x", "a"], 10) == 0.5
    assert reciprocal_rank({"a"}, ["a"], 10) == 1.0
    assert reciprocal_rank({"a"}, ["x"] * 10, 10) == 0.0
    assert reciprocal_rank({"a"}, ["x"] * 9 + ["a"], 10) == 0.1


def test_percentile_interpolates():
    xs = [1.0, 2.0, 3.0, 4.0]
    assert percentile([], 0.95) == 0.0
    assert percentile([7.0], 0.95) == 7.0
    assert percentile(xs, 0.5) == pytest.approx(2.5)
    assert percentile(xs, 0.0) == 1.0
    assert percentile(xs, 1.0) == 4.0


def test_fmt_rate_shows_n_and_interval():
    text = fmt_rate(3, 4)
    assert "75.0%" in text and "(3/4)" in text and "[" in text
    assert fmt_rate(0, 0) == "n/a"
