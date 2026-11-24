"""给留出集盖章：把文件指纹写进 holdout.seal.json，之后任何改动都能被发现。

为什么需要这个：留出集只有在"调完参数、看一眼、然后封存"之前才叫留出集。
一旦有人拿它调阈值，它就退化成第二个测试集，报告里的泛化数字就成了自欺。
所以用 sha256 把"出题那一刻的版本"钉住：跑最终评测前先 --verify，
指纹不一致就说明有人在中间改过题（或者干脆就是调过参之后回来微调）。

用法：
    python scripts/seal_holdout.py            # 盖章（已存在会拒绝，除非 --force）
    python scripts/seal_holdout.py --verify   # 校验，最终评测前必须跑
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ROOT / "data" / "eval" / "holdout.jsonl"
SEAL = ROOT / "data" / "eval" / "holdout.seal.json"


def fingerprint(path: Path) -> dict:
    raw = path.read_bytes()
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    dist = Counter(r["type"] for r in rows)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "n": len(rows),
        "dist": dict(sorted(dist.items())),
    }


def main() -> int:
    verify_only = "--verify" in sys.argv
    force = "--force" in sys.argv
    if not HOLDOUT.exists():
        raise SystemExit(f"找不到 {HOLDOUT}")

    now = fingerprint(HOLDOUT)
    if verify_only:
        if not SEAL.exists():
            print("❌ 还没有盖章，先跑 python scripts/seal_holdout.py")
            return 1
        old = json.loads(SEAL.read_text(encoding="utf-8"))
        if old["sha256"] != now["sha256"]:
            print(f"❌ 留出集被改过！\n  盖章时: {old['sha256'][:16]}… ({old['bytes']}B)\n"
                  f"  当前  : {now['sha256'][:16]}… ({now['bytes']}B)")
            print("  这意味着这份留出集不再是当初冻结的版本，基于它的数字不能当泛化证据。")
            return 1
        print(f"✅ 指纹一致 {now['sha256'][:16]}… {now['n']} 条 {now['dist']}")
        print(f"   盖章时间 {old['sealed_at']}")
        return 0

    if SEAL.exists() and not force:
        print("⚠️ 已经盖过章了，拒绝覆盖（用 --force 表示你确实要重新冻结）")
        return 1
    seal = {**now, "sealed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "usage": "只在全部调参结束后跑一次；跑过之后这份留出集即作废，不能再用来调任何参数。"}
    SEAL.write_text(json.dumps(seal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"✅ 已盖章 {now['sha256'][:16]}… {now['n']} 条 {now['dist']} → {SEAL.name}")
    print("   " + seal["usage"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
