from __future__ import annotations

import pytest

from app.calculator import CalcError, calculate


def test_basic_arithmetic_and_precedence():
    assert calculate("1+2*3") == 7
    assert calculate("(1+2)*3") == 9
    assert calculate("10/4") == 2.5
    assert calculate("7//2") == 3
    assert calculate("7%3") == 1


def test_unary_and_power():
    assert calculate("-3+5") == 2
    assert calculate("2**10") == 1024
    assert calculate("2**3**2") == 512  # 右结合，和 Python 一致


def test_division_by_zero_is_readable():
    with pytest.raises(CalcError, match="除数不能为 0"):
        calculate("1/0")


def test_power_limit_blocks_dos():
    """9**9**9 会让解释器算到卡死，必须在参数上就挡住。"""
    with pytest.raises(CalcError, match="指数"):
        calculate("9**9**9")


def test_rejects_names_and_calls():
    for expr in ("__import__('os').system('dir')", "abs(-1)", "x+1", "1 if 1 else 2"):
        with pytest.raises(CalcError):
            calculate(expr)


def test_rejects_bool_and_complex():
    with pytest.raises(CalcError):
        calculate("1+True")
    with pytest.raises(CalcError):
        calculate("1j+1")
