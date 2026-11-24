"""预下载嵌入模型：只联网一次，之后 ingest 完全离线。

用法：python scripts/fetch_model.py   # 下到 .model/bge-small-zh-v1.5，已存在则跳过

为什么单独写：fastembed 自带下载会一路重试且报错埋在日志里；下完之后 app.embed 直接用
本地目录，评测不会因为网络抖动导致指标不可复现。

实测速度（2026-11-24，本机）：hf-mirror 7~13 KB/s（95MB 的 onnx 要 2 小时），
modelscope 4.7 MB/s（13 秒）。所以顺序是 modelscope → hf_hub → hf-mirror 裸 HTTP。
"""

from __future__ import annotations

import argparse
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import certifi

    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:  # pragma: no cover - 没装 certifi 时退回系统证书
    SSL_CTX = ssl.create_default_context()  # noqa: E501

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) kb-agent/0.1"

# onnx 推理 + 分词的全部依赖，缺一个都跑不起来
FILES = [
    "config.json",
    "ort_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "model_optimized.onnx",
]


def _modelscope_url(repo: str, name: str) -> str:
    """modelscope 的文件地址格式和 HF 不一样：repo 和文件名都走 query 参数。"""
    return f"https://modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={urllib.parse.quote(name)}"


def _raw_download(url: str, dest: Path) -> None:
    """裸 HTTP 下载，带 Range 续传；镜像偶尔 302 到 CDN 会 403，所以只是备选路径。"""
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": UA}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120, context=SSL_CTX) as resp:
        total = have + int(resp.headers.get("Content-Length") or 0)
        mode = "ab" if resp.status == 206 else "wb"
        if mode == "wb":
            have = 0
        done, last = have, time.time()
        with open(part, mode) as fh:
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                fh.write(block)
                done += len(block)
                if time.time() - last > 2:
                    pct = 100 * done / total if total else 0
                    print(f"\r    {dest.name}: {done / 1048576:.1f}/{total / 1048576:.1f} MB ({pct:.0f}%)",
                          end="", flush=True)
                    last = time.time()
    if total and part.stat().st_size != total:
        raise RuntimeError(f"{dest.name} 长度不符：{part.stat().st_size} != {total}")
    part.replace(dest)
    print(f"\r    {dest.name}: {dest.stat().st_size / 1048576:.1f} MB ✓" + " " * 20)


def _fetch(name: str, repo: str, mirror: str, dest: Path, tries: int = 4, raw: bool = False) -> None:
    from huggingface_hub import hf_hub_download  # 延迟导入：只用裸 HTTP 时不必装

    delay = 15
    for attempt in range(1, tries + 1):
        try:
            _raw_download(_modelscope_url(repo, name), dest / name)
            print(f"    {name}: ✓ modelscope ({dest.joinpath(name).stat().st_size / 1048576:.1f} MB)")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"    {name}: modelscope 失败 {type(exc).__name__} {str(exc)[:60]}", flush=True)
        if not raw:
            try:
                hf_hub_download(
                    repo_id=repo,
                    filename=name,
                    endpoint=mirror,
                    local_dir=str(dest),
                    cache_dir=str(dest.parent / ".hf"),
                )
                print(f"    {name}: ✓ ({dest.joinpath(name).stat().st_size / 1048576:.1f} MB)")
                return
            except Exception as exc:  # noqa: BLE001 - 要把可读原因打出来
                print(f"    {name}: hf_hub 失败 {type(exc).__name__} {str(exc)[:80]}", flush=True)
        url = f"{mirror.rstrip('/')}/{repo}/resolve/main/{urllib.parse.quote(name)}?download=true"
        try:
            _raw_download(url, dest / name)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"    {name}: 直连也失败 {type(exc).__name__} {str(exc)[:80]}", flush=True)
        if attempt < tries:
            print(f"    {name}: {delay}s 后重试（{attempt}/{tries}）", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qdrant/bge-small-zh-v1.5")
    ap.add_argument("--dest", default=".model/bge-small-zh-v1.5")
    ap.add_argument("--mirror", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    ap.add_argument("--raw", action="store_true", help="跳过 hf_hub，直接走镜像 HTTP 下载")
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    missing = 0
    for name in FILES:
        target = dest / name
        if target.exists() and target.stat().st_size:
            print(f"    {name}: 已存在，跳过")
            continue
        print(f"    {name}: 下载中 …", flush=True)
        try:
            _fetch(name, args.repo, args.mirror, dest, raw=args.raw)
        except Exception as exc:  # noqa: BLE001
            missing += 1
            print(f"    {name}: 放弃。{exc}", file=sys.stderr)
        if not target.exists():
            missing += 1

    if missing:
        print(f"\n有 {missing} 个文件没下下来。可以把 --mirror 换成别的镜像重跑（已下好的会跳过）。", file=sys.stderr)
        return 1
    print(f"完成，模型目录: {dest.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
