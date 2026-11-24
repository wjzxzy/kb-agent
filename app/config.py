"""单一配置源：所有可调参数都在这里，代码里不出现魔法数字。

为什么集中：调参时只改一个文件，评测结果和代码版本能对得上；
面试被问"阈值怎么定的"时，能直接指着这一页讲。
"""

from __future__ import annotations

import os
from pathlib import Path

# .env 缺失时不报错（pytest 要在没有 key 的机器上跑通）
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # pragma: no cover - 依赖没装时才走这里
    pass

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
TRACE_DIR = DATA_DIR / "traces"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
VECTORS_PATH = INDEX_DIR / "vectors.npy"
META_PATH = INDEX_DIR / "meta.json"
MANIFEST_PATH = CORPUS_DIR / "manifest.json"

# ---------------------------------------------------------------- 切分
# 目标 350-500 字：太短则一段话被切成两半，太长则检索命中后塞进上下文的全是噪音
CHUNK_TARGET_CHARS = 420
CHUNK_MIN_CHARS = 300
CHUNK_MAX_CHARS = 700
# 重叠是为了让"跨段落的因果句"不被切断丢掉；80 字约等于一段结论句
CHUNK_OVERLAP_CHARS = 80

# ---------------------------------------------------------------- 向量
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
EMBED_DIM = 512
EMBED_BATCH = 32
# 预下载的本地模型目录（scripts/fetch_model.py 生成）；存在就不联网
MODEL_DIR = ROOT / ".model" / "bge-small-zh-v1.5"
# 镜像：国内直连 huggingface.co 基本不通，只在需要下载时用
HF_MIRROR = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")

# ---------------------------------------------------------------- 检索
BM25_K1 = 1.5
BM25_B = 0.75
RECALL_K = 20  # 两路各召回 20，融合后取前 5
FUSE_K = 60  # RRF 的平滑常数，取 60 是论文默认值，对小语料不敏感
TOP_K = 5
# 拒答规则（只有真模型下生效；hashing 向量的余弦没有语义，见 retriever._decide）：
#   1. 最相关块的余弦 < REFUSE_COS_HARD  —— 整个库里没有一句话跟问题沾边
#   2. 余弦 < REFUSE_COS_SOFT 且命中的查询词 <= REFUSE_MIN_HITS —— 蹭到词但没有实质相关
# 这两个余弦值是用 bge-small-zh-v1.5 在 50 题上扫出来的水位（0.45 / 0.55），
# 属于"看过测试集"的调参，报告里必须标注；留出集只用来验证，不能再调。
# MIN_HITS 取 1 而不是 2：实测两者拒答召回相同（都是 3/10），但取 2 会多误拒 2 条。
# 误拒一个能答的问题是"最坏的错"（用户问得到答案却被拒），所以往保守方向取。
REFUSE_COS_HARD = 0.45
REFUSE_COS_SOFT = 0.55
REFUSE_MIN_HITS = 1

# ---------------------------------------------------------------- LLM
LLM_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
LLM_TEMPERATURE = 0.0  # 评测要可复现，温度必须为 0
LLM_MAX_TOKENS = 600
MAX_STEPS = 6  # Agent 最多 6 步，第 7 步必然停（有测试证明）

# ---------------------------------------------------------------- 工具
# 记账工具默认用内置 SQLite 演示账本（评测要可复现）；设了 BASE_URL 就走真 API
LEDGER_BASE_URL = os.getenv("LEDGER_BASE_URL", "").strip()
LEDGER_DB = DATA_DIR / "ledger" / "demo.db"
# 答案层：资料里找不到时说这句，别让模型自由发挥（评测按关键词判定是否拒答）
REFUSAL_TEXT = "资料里没有找到能回答这个问题的内容"

# ---------------------------------------------------------------- 成本
# 单价是会变的外部事实，所以写在这里、连着核对日期一起进报告。
# 依据 2026-11-24 官网定价页（deepseek-flash 档）：高峰输入 ¥2 / 输出 ¥8 每百万 token，
# 空闲时段半价。这里按**高峰价**算，得到的是成本上界（宁可报高不报低）。
# 缓存命中价未单独算：命中会让我们高估，属于保守方向。
PRICE_INPUT_PER_M = 2.0
PRICE_OUTPUT_PER_M = 8.0
PRICE_CHECKED_AT = "2026-11-24"
# 单价刻意不写在这里：它是会变的外部事实，批 3 跑评测前按官网核对，
# 连同取值日期一起写进 eval/report.md，避免"拍脑袋的单价"污染成本指标。
