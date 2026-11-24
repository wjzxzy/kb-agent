from __future__ import annotations

import pytest

from app import config, ledger


@pytest.fixture()
def db(workdir, monkeypatch):
    """每个用例一个临时库，不污染 data/ledger/demo.db。"""
    monkeypatch.setattr(config, "LEDGER_DB", workdir / "t.db")
    monkeypatch.setattr(config, "LEDGER_BASE_URL", "")
    ledger.ensure_demo_db()
    return workdir / "t.db"


def test_month_summary_matches_hand_calc(db):
    got = ledger.query_ledger("summary", month="2026-11")
    assert got["total_yuan"] == 1491.5
    by = {i["category"]: (i["yuan"], i["n"]) for i in got["by_category"]}
    assert by["餐饮"] == (80.5, 2)
    assert by["房租"] == (1200.0, 1)


def test_total_of_october(db):
    assert ledger.query_ledger("total", month="2026-10")["total_yuan"] == 1260.0


def test_category_filter(db):
    got = ledger.query_ledger("summary", month="2026-11", category="学习")
    assert len(got["by_category"]) == 1
    assert got["by_category"][0]["yuan"] == 199.0


def test_records_limit_clamped(db):
    got = ledger.query_ledger("records", month="2026-11", limit=99)
    assert len(got["items"]) == 5  # 11 月一共 5 笔，limit 被夹到 20 也不会多


def test_bad_month_rejected(db):
    for bad in ("11月", "2026-1", "2026/11"):
        with pytest.raises(ledger.LedgerError, match="YYYY-MM"):
            ledger.query_ledger("summary", month=bad)


def test_unknown_action_rejected(db):
    with pytest.raises(ledger.LedgerError, match="summary/total/records"):
        ledger.query_ledger("drop_table")
