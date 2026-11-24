"""计算器工具：用 ast 白名单解析表达式，绝不 eval。

为什么不用 eval：模型生成的字符串可能带 `__import__('os').system(...)`。
即使用正则过滤数字和运算符也不安全（`9**9**9` 这种能把进程算死）。
ast 只放行"常量 + 四则运算"这几类节点，剩下的直接拒绝——白名单比黑名单可证明。
"""
from __future__ import annotations

import ast
import operator

MAX_POW = 64  # 指数上限：防止 9**9**9 这类表达式把 CPU 拖死
MAX_ABS = 1e15  # 结果上限：防止天文数字撑爆序列化

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


class CalcError(ValueError):
    """表达式不合法（给模型看的错误信息，必须能指导它改参数）。"""


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError(f"只支持数字常量，收到 {type(node.value).__name__}")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _OPS.get(type(node.op))
        if op is None:
            raise CalcError(f"不支持的运算符 {type(node.op).__name__}，只允许 + - * / // % **")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POW:
            raise CalcError(f"指数 {right} 超过上限 {MAX_POW}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise CalcError("除数不能为 0")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _eval(node.operand)
        raise CalcError("只支持正负号")
    raise CalcError(f"不支持的语法 {type(node).__name__}，只允许数字和四则运算")


def calculate(expr: str) -> float:
    """算一个纯算术表达式；非法输入抛 CalcError（调用方要把它回喂给模型）。"""
    expr = (expr or "").strip()
    if not expr:
        raise CalcError("表达式为空")
    if len(expr) > 200:
        raise CalcError("表达式太长（>200 字符）")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"语法错误：{exc.msg}") from exc
    value = _eval(tree)
    if isinstance(value, complex):
        raise CalcError("不支持复数")
    if abs(value) > MAX_ABS:
        raise CalcError(f"结果超过上限 {MAX_ABS:g}")
    return float(value)
