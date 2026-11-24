"""文本 -> 向量。两个实现共用一个接口，评测报告里必须写明用的是哪一个。

为什么留降级路径：fastembed 首次运行要下 ~100MB 模型，国内网络常失败。
失败时不能让整条链路断掉——降级成哈希向量照样能跑通、能出数字，
但必须在 report.md 顶部用 ⚠️ 标注，否则就等于用一个假的向量结果冒充真模型。
"""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np

from . import config


class HashingEmbedder:
    """降级方案：字符 2-gram 哈希到固定维度。无语义能力，只保证链路可跑。"""

    name = "hashing-2gram-512"
    degraded = True

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), config.EMBED_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            s = re.sub(r"\s+", "", text)
            for j in range(max(len(s) - 1, 0)):
                digest = hashlib.md5(s[j : j + 2].encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % config.EMBED_DIM
                out[i, idx] += 1.0 if digest[4] & 1 else -1.0
        return _l2_normalize(out)


class FastEmbedder:
    """主方案：BAAI/bge-small-zh-v1.5，512 维，中文小语料上性价比最高的一档。"""

    name = f"fastembed:{config.EMBED_MODEL}"
    degraded = False

    def __init__(self) -> None:
        from fastembed import TextEmbedding

        if config.MODEL_DIR.is_dir() and (config.MODEL_DIR / "model_optimized.onnx").exists():
            # 本地目录优先：评测要可复现，不能被网络抖动影响
            self._model = TextEmbedding(specific_model_path=str(config.MODEL_DIR))
            return

        # 没有本地模型才联网：镜像 + 项目内缓存，避免写 AppData
        os.environ.setdefault("HF_ENDPOINT", config.HF_MIRROR)
        os.environ.setdefault("HF_HOME", str(config.ROOT / ".hf"))
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        self._model = TextEmbedding(model_name=config.EMBED_MODEL, cache_dir=str(config.ROOT / ".hf"))

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = list(self._model.embed(texts, batch_size=config.EMBED_BATCH))
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def load_embedder(prefer_fastembed: bool = True) -> HashingEmbedder | FastEmbedder:
    """优先真模型；任何异常都降级，绝不静默返回随机向量。"""
    if not prefer_fastembed:
        return HashingEmbedder()
    try:
        return FastEmbedder()
    except Exception as exc:  # noqa: BLE001 - 要把原因打给用户看
        print(f"[warn] 嵌入模型加载失败，降级为 {HashingEmbedder.name}：{exc}")
        return HashingEmbedder()
