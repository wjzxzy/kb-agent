"""记账工具：默认读内置 SQLite 演示账本，配了 LEDGER_BASE_URL 就走 HTTP。

为什么要双实现：评测要可复现，不能依赖「那台公网服务器今天还开着」；
但面试时又要能说"这套代码接的是我自己部署的记账 API"。所以默认本地、可选远端。
金额一律用整数分存储，避免浮点累加误差（0.1+0.2 那种坑在账本里最刺眼）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,        -- YYYY-MM-DD
    category TEXT NOT NULL,
    amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
    note TEXT NOT NULL DEFAULT ''
)
"""

# 演示数据：2026-10 与 2026-11 两个月，答案在报告里可以手算核对
SEED = [
    ("2026-10-03", "餐饮", 4000, "食堂充值"),
    ("2026-10-11", "交通", 2000, "地铁"),
    ("2026-10-05", "房租", 120000, "10 月房租"),
    ("2026-11-02", "餐饮", 3250, "食堂充值"),
    ("2026-11-08", "餐饮", 4800, "同学聚餐"),
    ("2026-11-09", "交通", 1200, "打车"),
    ("2026-11-12", "学习", 19900, "课程"),
    ("2026-11-05", "房租", 120000, "11 月房租"),
]


class LedgerError(ValueError):
    """参数不合法（错误信息要能直接回喂给模型，让它改调用参数）。"""


def _conn(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_demo_db(path: Path | None = None) -> Path:
    path = path or config.LEDGER_DB
    conn = _conn(path)
    with conn:
        conn.execute(SCHEMA)
        if conn.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 0:
            conn.executemany(
                "INSERT INTO records (day, category, amount_cents, note) VALUES (?,?,?,?)", SEED
            )
    conn.close()
    return path


def _month_clause(month: str) -> tuple[str, list[str]]:
    if not month:
        return "", []
    if len(month) != 7 or month[4] != "-" or not month.replace("-", "").isdigit():
        raise LedgerError(f"month 必须是 YYYY-MM 格式，收到 {month!r}")
    return " WHERE day LIKE ?", [month + "-%"]


def _summary(db: Path, month: str, category: str = "") -> dict:
    conn = _conn(db)
    where, params = _month_clause(month)
    if category:
        where += (" AND " if where else " WHERE ") + "category = ?"
        params.append(category)
    rows = conn.execute(
        f"SELECT category, SUM(amount_cents) AS cents, COUNT(*) AS n FROM records{where} "
        "GROUP BY category ORDER BY cents DESC",
        params,
    ).fetchall()
    conn.close()
    items = [{"category": r["category"], "yuan": round(r["cents"] / 100, 2), "n": r["n"]} for r in rows]
    return {"month": month or "全部", "total_yuan": round(sum(i["yuan"] for i in items), 2), "by_category": items}


def _total(db: Path, month: str) -> dict:
    conn = _conn(db)
    where, params = _month_clause(month)
    cents, n = conn.execute(f"SELECT COALESCE(SUM(amount_cents),0), COUNT(*) FROM records{where}", params).fetchone()
    conn.close()
    return {"month": month or "全部", "total_yuan": round(cents / 100, 2), "n": n}


def _records(db: Path, month: str, category: str, limit: int) -> dict:
    conn = _conn(db)
    where, params = _month_clause(month)
    if category:
        where += (" AND " if where else " WHERE ") + "category = ?"
        params.append(category)
    rows = conn.execute(
        f"SELECT day, category, amount_cents, note FROM records{where} ORDER BY day DESC LIMIT ?",
        [*params, limit],
    ).fetchall()
    conn.close()
    return {
        "month": month or "全部",
        "category": category or "全部",
        "items": [
            {"day": r["day"], "category": r["category"], "yuan": round(r["amount_cents"] / 100, 2), "note": r["note"]}
            for r in rows
        ],
    }


def query_ledger(action: str, month: str = "", category: str = "", limit: int = 10) -> dict:
    """统一入口：action ∈ {summary, total, records}。"""
    if action not in {"summary", "total", "records"}:
        raise LedgerError(f"action 只能是 summary/total/records，收到 {action!r}")
    if action == "records":
        limit = max(1, min(int(limit or 10), 20))
    if config.LEDGER_BASE_URL:
        return _http(action, month, category, limit)
    db = ensure_demo_db()
    if action == "summary":
        return _summary(db, month, category)
    if action == "total":
        return _total(db, month)
    return _records(db, month, category, limit)


def _http(action: str, month: str, category: str, limit: int) -> dict:
    """远端模式：假设记账 API 提供 /api/{action}，参数同名。失败就抛，由 Agent 决定怎么说。"""
    import httpx

    params = {"month": month, "category": category, "limit": limit}
    try:
        resp = httpx.get(f"{config.LEDGER_BASE_URL.rstrip('/')}/api/{action}", params=params, timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:  # noqa: BLE001 - 远端不可用要如实告诉用户，不要假装有数据
        raise LedgerError(f"记账 API 调用失败：{type(exc).__name__} {str(exc)[:80]}") from exc
