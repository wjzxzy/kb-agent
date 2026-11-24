# kb-agent

把 8 篇 Markdown 学习笔记切成带**标题路径**的块，用**本地中文向量模型**编码成 512 维向量，
BM25 + 向量双路召回、RRF 融合，再由一个最多 6 步的 function-calling Agent 调用 3 个工具回答问题，
带引用、带拒答、带成本统计。

**当前状态：批 1–3 全部完成**，`report.md` 里是实测数字。

| 指标 | 结果 | n |
|---|---|---|
| 答案要点覆盖通过率 | **95.0%**（CI [84%, 99%]） | 40 |
| 拒答正确率 | **100%** | 10 |
| 工具任务成功率 | **100%** | 10 |
| 端到端 P50 / P95 | **2420 / 3229 ms** | 60 |
| 单题成本 | **¥0.0098** | 60 |
| 留出集（未调参）答案通过 | **87.5%** | 8 |

本机复现：`pytest -q` → **80 passed**。桌面环境跑 `uvicorn app.api:app --port 8000` 即可调 `/ask`。

---

## 现在能做什么

```bash
# 建索引
python -m app.cli ingest corpus --show 3

# 检索（只看召回，不调 LLM，0.5ms 出结果）
python -m app.cli search "余弦相似度和欧氏距离怎么选"

# 四行消融：BM25 单路 / 向量单路 / RRF / RRF+邻接扩展
python -m app.cli eval

# 完整问答（Agent + 工具 + 引用），单条约 2~3 秒、¥0.01
python -m app.cli ask "2026 年 11 月餐饮花了多少"

# 端到端评测 60 题（40 可答 + 10 应拒 + 10 工具），约 ¥0.6、5 分钟
python -m app.evaluate_e2e

# 只看 3 条、快速验证链路是否通
python -m app.evaluate_e2e --limit 3

# 一条命令演示全流程（索引 -> 检索 -> 问答 -> 数字），断网用 --offline
python scripts/demo.py --fast
```

`search` 会打印每个命中块的 `chunk_id`、标题路径、以及它是被 **BM25 第几名 / 向量第几名** 召回的——这是排查"为什么这块排第一"最直接的证据。`eval` 输出 Recall@5、MRR@10、拒答召回、误拒率、检索 P95 和平均上下文长度，并写 `data/eval/report-batch2.json`。

### 留出集（封存中，别动）

`data/eval/holdout.jsonl` 是 10 条**只在最后跑一次**的题（B6 + C2 + D2，取自 50 题几乎没覆盖的 `05` / `03` / `02` / `06` / `01`），用来估计"如果没在这 50 题上调过参，效果大概掉多少"。

```bash
python scripts/check_eval.py data/eval/holdout.jsonl   # 结构 + 锚点
python scripts/seal_holdout.py --verify                # 跑最终评测前必须过这一关
```

`holdout.seal.json` 里存了 sha256 指纹：题目被改一个字节都会报 ❌。**这条纪律的意义在于**——一旦拿留出集调过阈值，它就变成第二个测试集，报告里"泛化"的说法就作废了。`eval` 子命令只读 `questions.jsonl`，不会误跑到留出集上。

---

## 快速开始

```bash
# 1. 依赖（Python 3.13；如已建好 .venv 可跳过）
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt

# 2. 预下载嵌入模型：只跑一次，约 95MB，之后完全离线（走 modelscope，实测 13 秒）
.venv/Scripts/python scripts/fetch_model.py

# 3. 建索引
.venv/Scripts/python -m app.cli ingest corpus --show 3

# 4. 跑测试
.venv/Scripts/python -m pytest -q
```

**第 2 步下不下来会怎样？** 不会崩。`load_embedder()` 会降级到 `hashing-2gram-512`（字符 2-gram 哈希），链路照跑，但 CLI 会打 `⚠️ 降级`，`meta.json` 里 `degraded=true`。降级向量没有语义能力，**这种情况下算出来的召回率不能写进简历**。

**为什么下载脚本先试 modelscope**：本机实测 hf-mirror 只有 7~13 KB/s（95MB 的 onnx 要两小时），modelscope 4.7 MB/s（13 秒）。同一个仓库、同样的文件，六个配置文件的字节完全一致。

---

## 目录结构

```
kb-agent/
├── app/
│   ├── config.py      # 所有常量：切分尺寸、BM25 参数、模型名、路径
│   ├── sections.py    # md -> Section（按标题切节，代码围栏里的 # 不算标题）
│   ├── chunks.py      # Section -> Block -> Chunk（装块、重叠、原子块保护）
│   ├── ingest.py      # 遍历语料、分配序号、产出 manifest（编排层）
│   ├── embed.py       # 文本 -> 512 维向量（fastembed / 哈希降级）
│   ├── index.py       # Chunk + 向量 -> 落盘 / 加载
│   ├── tokenize.py    # jieba 分词 + 停用词（BM25 的输入）
│   ├── bm25.py        # 自己实现的 Okapi BM25（含命中词数，供拒答用）
│   ├── fusion.py      # 向量点积 topk + RRF 融合（纯函数）
│   ├── retriever.py   # 两路召回 -> 融合 -> 拒答判定
│   ├── context.py     # 命中块 + 邻接块 -> prompt 上下文
│   ├── metrics.py     # Wilson 区间 / Recall / MRR / 分位数
│   ├── evaluate.py    # 四行消融的跑分逻辑
│   ├── reporting.py   # 把跑分结果渲染成 markdown 表
│   ├── calculator.py  # ast 白名单计算器（不用 eval）
│   ├── ledger.py      # 演示账本（SQLite）+ 可选 HTTP 适配器
│   ├── tools.py       # 3 个工具的 schema 与派发（错误回喂，不抛异常）
│   ├── agent.py       # function-calling 主循环（≤6 步）+ trace 落盘
│   ├── judge.py       # 判分：关键词组覆盖率 / 拒答判定
│   ├── evaluate_e2e.py# 端到端评测（50 题 + 10 工具题 + 留出集验签）
│   ├── api.py         # FastAPI /ask、/health
│   └── cli.py         # ingest / search / eval / ask
├── corpus/            # 8 篇笔记（输入，别改）
├── data/index/        # 产物：chunks.jsonl / vectors.npy / meta.json
├── data/eval/         # 题库 50 条 + 工具题 10 条 + 答案关键词 + 留出集（封存）
├── data/traces/       # 每次问答的 trace（tool_calls / 引用 / 成本）
├── scripts/           # fetch_model / check_eval / seal_holdout / render_eval
│   └── fetch_model.py # 预下载模型（带重试和镜像）
├── tests/             # 80 个测试：切分 / 索引 / BM25 / 检索 / 指标 / 工具 / 判分 / Agent
├── report.md          # 评测报告（由 scripts/make_report.py 生成，别手改）
├── docs/              # 批 1/2/3 交付报告、留出集说明、部署清单、90 秒讲解稿
├── Dockerfile
└── requirements.txt
```

---

## 数据怎么流动

```
corpus/*.md
   │  sections.split_sections()   按标题切节，代码围栏里的 # 不算标题
   ▼
Section(path="A > B > C", body, start)
   │  chunks.to_blocks() 按空行切块；代码块、连续表格行各自整块
   ▼
Block(text, start)
   │  chunks.chunk_section()  装到 ~420 字换块，下一块开头带上一块末尾 80 字
   ▼
Chunk(chunk_id, text="路径\n\n正文", char_start, char_end, ...)
   │  embed()            bge-small-zh-v1.5，512 维，L2 归一
   ▼
data/index/chunks.jsonl + vectors.npy + meta.json
```

`chunks.jsonl` 一行一个块，字段：

| 字段 | 含义 | 谁会用到 |
|---|---|---|
| `chunk_id` | `{doc_id}#{标题slug}#{序号}`，同一输入永远一样 | 引用、badcase 定位、去重 |
| `doc_id` | 文件名（不含 .md） | 报告里说"问题出在哪篇" |
| `section_path` | `父 > 子 > 孙` | 答案里显示出处 |
| `text` | 标题路径 + `\n\n` + 正文 | 送进嵌入模型和 LLM 的就是它 |
| `char_start` / `char_end` | 在**原文**里的字符区间 | 批 2 前端高亮、核对引用没编造 |
| `n_chars` | `len(text)` | 统计长度分布 |
| `has_code` | 正文含 ` ``` ` | 排查"代码被切开" |

---

## 三个关键设计（面试要能讲清）

**1. 标题路径拼进 chunk 正文。**
一个块正文可能只有"求最小值时初始值要设成无穷大"，脱离上下文谁也不知道在讲什么。拼上 `第 4 天 · 滑动窗口专项 > 209. 长度最小的子数组 > 评语` 之后，向量空间里它自动靠近"滑动窗口"这一簇，BM25 也能命中标题里的词。代价是每块多花十几到几十字——乘 517 块也就几千字，值。

**2. 代码块和表格永远不切开。**
按字数硬切会把一个函数劈成两半，前半段还给 LLM 看等于喂噪声。所以切分单位是"块"（空行分隔 / 代码围栏 / 连续表格行），装不下就整块挪到下一个 chunk，宁可超一点。代价：3 个块超过 700 字（见下）。

**3. 重叠只发生在普通正文的块边界。**
块与块之间留 80 字重叠，是为了让"上一块结尾提出、下一块开头回答"的语义不至于断在边界上。但**代码块结尾不留重叠**（`_overlap_tail` 发现奇数个 ` ``` ` 就放弃），否则下一块开头会带半截代码。重叠的起点要按回推后的偏移算，否则引用会指到错误位置。

---

## 检索层怎么设计的（批 2）

**1. 为什么融合用 RRF 而不是加权求和。**
BM25 分可以到 10+，余弦相似度在 0~1，两者量纲不同；加权求和时权重怎么定都是拍脑袋，而且换嵌入模型就得重调。RRF 只看名次（`1/(60+rank)`），不用归一化，两路同时命中的块自然排前面。代价是丢掉了"分数差多少"的信息——同一名次内部分不出高下，所以融合后取前 5 靠的是名次共识，不是分数。

**2. 为什么邻接扩展不参与排序。**
命中块的上一块/下一块经常是同一个结论的上下文，塞进 prompt 有用。但如果它们能挤进 top5，`Recall@5` 就变成"我扩了邻居所以命中"的注水数字。所以扩展只发生在 `context`（喂给模型的），`hits`（算分用的）永远只有真正被检索命中的块。表里最后一行 Recall 与第三行完全一样，就是这个设计的证据。

**3. 拒答为什么要两个条件同时成立。**
只看融合分不够：题库里"问 PostgreSQL 版本"这种题，会因为"数据库/SQLite"这些词被召回，分数并不低。所以要再加一条"命中的查询词 ≤ 2 个"——词对上了但没有实质相关。反过来只看命中词数也不行：口语化的合法问题经常只命中 1~2 个词。两条同时成立才拒，是"宁可多答一句，也别张口就拒"的取舍。

---

## Agent 与 API（批 3）

### 一次请求经过什么

```
POST /ask {"question": "..."}
   │  api.py：问句校验（2~500 字）
   ▼
Agent.answer()
   │  第 1 步：把问句交给 LLM，附 3 个工具 schema
   ├─ LLM 说"调 search_knowledge_base" → retriever 双路召回 → 返回 top5 块（带 chunk_id）
   ├─ LLM 说"调 query_ledger"        → SQLite 聚合 → 返回数字
   ├─ LLM 说"调 calculate"           → ast 白名单求值 → 返回数字
   │  （每步都把工具结果作为 tool 消息回喂；最多 6 步，超了强制收口）
   ▼
最终回答（要求带 chunk_id 引用；无关问题只回固定拒答句）
   │  judge 只用于离线评测，不在线调用
   ▼
{answer, refused, citations, steps, tool_calls, latency_ms, cost_yuan}
```

### 三个工具

| 工具 | 参数 | 为什么需要 | 失败时怎么表现 |
|---|---|---|---|
| `search_knowledge_base` | `query`, `top_k∈[1,8]` | 唯一的信息来源，回答必须有它的返回 | 无命中返回 `refused=true`，Agent 据此拒答 |
| `query_ledger` | `action∈{summary,total,records}`, `month=YYYY-MM`, `category`, `limit` | 金额类事实不能靠模型心算 | 月份格式错 → `{"error": "month 需要 YYYY-MM"}` 回喂给模型自纠 |
| `calculate` | `expression` | 算术必须可复现，不能靠 LLM 算 | 非法表达式 → `{"error": ...}`，不让异常穿透 |

**为什么计算器不用 `eval`**：`eval("__import__('os').system('rm -rf /')")` 这种事只要发生一次就够写进事故报告；`9**9**9` 也能把进程算死。所以只放行 `+ - * / // % **` 和数字，指数上限 64、绝对值上限 1e15。

### 拒答是两层的（面试高频追问）

1. **检索层**（不花钱）：余弦 < 0.45 直接拒；0.45~0.55 且关键词命中 ≤1 也拒。10 条应拒题拦下 3 条，误拒 0/40。
2. **答案层**：模型读到上下文后，按 system prompt 判断"资料里没有"，回固定的 `REFUSAL_TEXT`。剩下 7 条靠这层拦住，合计 10/10。

只做第一层会把 7 条该拒的答成"根据资料，可能是…"；只做第二层则每道无关问题都要花一次 LLM 调用的钱。两层分工的意义是**便宜的过滤器先挡，贵的判断后兜**。

### 调用方式

```bash
curl -s -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "2026 年 11 月餐饮花了多少"}'
# {"answer":"2026 年 11 月餐饮一共花了 80.5 元，共 2 笔记录。","refused":false,
#  "citations":[],"steps":2,"tool_calls":[{"tool":"query_ledger",...}],
#  "latency_ms":1294,"cost_yuan":0.0041,...}
```

---

## 已知限制（诚实清单，不许藏）

1. **语料是"短节密集"结构**：517 个块里 median 只有 232 字，128 个块短于 150 字。没有把短节合并成 420 字，因为合并会跨主题，反而破坏"块内单一主题"这个前提。副作用是短块的向量信息量少，批 2 要靠 BM25 兜住精确词命中。
2. **3 个块超过 700 字上限**：都是单个不可分块（长段落没有空行，或整段代码）。这是"不切碎代码/表格"的必然代价，已知接受。
3. **`jieba` 已装但批 1 没用**：中文分词是批 2 的 BM25 才需要。
4. **降级模式下的数字无效**：`hashing-2gram-512` 只保证链路通，不代表语义检索能力。
5. **检索层拒答只能拦住 3/10，剩下的必须靠模型**：10 条应拒题里，检索层能拒掉 3 条（余弦 < 0.45，或余弦 < 0.55 且只命中 1 个词），误拒 0/40。另外 7 条的分数与合法问题几乎重叠（例如 D-05 余弦 0.566，合法题 B-06 是 0.565），**用检索分数无论如何切不开**——这部分只能在批 3 让模型读上下文后说"资料里没有"，属于答案层拒答。这个分工要在报告里写清楚，不能把 3/10 当成最终拒答能力。
6. **拒答阈值看过测试集**：0.45 / 0.55 是在这 50 题上扫出来的水位，属于轻度调参。留出集 10 条只用来验证，不能再拿来调。
8. **判分器是关键词组，不是语义判分**：同义改写会漏判（B-15 就是一例），否定句可能误判为通过。试过 3-gram 与本地向量余弦两种判分，前者对中文改写太严，后者区分不开"同一件事的两面"（相邻两题要点互相 0.78）。所以判分数字要按"下界"读。
7. **题库覆盖倾斜**：`07-AI应用八股` 32 个块被 23 道题覆盖，`03-算法题库` 233 个块只有 1 道题。所以 Recall@5 偏高有"干扰项多但问得集中"的成分，不能等同于真实场景的检索难度。

---

## 测试覆盖了什么

`pytest -q` → **80 passed**。测的不是"跑得通"，而是这些容易错的地方：

- 空文件 / 只有标题的节 → 不产生空块
- 首个标题之前的正文（前言）→ 必须保留，且 `char_start` 要指对
- 代码围栏里的 `## 注释` → 不是标题
- 代码块 / 表格 → 不被切成两个 chunk
- 长节 → 切成多块，且每块不超上限
- 相邻块 → 重叠部分确实来自上一块原文
- 重复标题 → `chunk_id` 仍唯一（序号是文档级累加的）
- `char_start/char_end` → 能从原文精确切回来
- 索引落盘 → 形状 `(n, 512)`、L2 归一、两次构建字节级一致、加载往返一致
- BM25 → idf 恒为正（df==N 时也不为负）、长文档分数被长度归一化压低、零命中不返回结果
- RRF → 融合分等于两路 `1/(60+rank)` 之和、两路都命中的块排在单路命中的块前面
- 拒答 → 无命中必拒、余弦硬阈值单独起作用、软规则要两个条件同时成立、降级索引绝不语义拒答
- 上下文 → 邻接扩展只加 `context` 不加 `hits`、去重且按原文位置排序
- 指标 → Wilson 区间包住点估计、`0/10` 的上界不为 0、MRR 取第一个金标的位置
- 计算器 → `9**9**9` 被拒、`__import__('os')` 被拒、除零报 `除数不能为 0`
- 账本 → 11 月总额 1491.5 / 餐饮 80.5（两笔）/ 房租 1200，`"11月"` 这种格式被拒
- 工具派发 → 坏 JSON 只返回错误不抛、未知工具列出可用名、每次调用都进 `calls`
- 判分 → 应拒/误拒/可答三种分支、`must_cite` 缺引用判失败
- Agent → 两步工具后带引用收口、`REFUSAL_TEXT` 触发拒答、第 7 步强制收口、工具错误回喂后自纠、trace 落盘、每请求独立的上下文
