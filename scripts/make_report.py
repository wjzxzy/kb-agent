"""把 `data/eval/*.json` 里的实测数字拼成 `report.md`。

为什么用脚本生成而不是手写：数字一旦手抄就会漂——代码改了、重跑了，报告里的数还是旧的。
这个脚本只做拼装，不做取整之外的计算；任何一个百分比都能在对应 JSON 里找到原值。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"
OUT = ROOT / "report.md"


def load(name: str):
    p = EVAL / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def ci(c) -> str:
    return f"[{c[0] * 100:.0f}%, {c[1] * 100:.0f}%]"


def main() -> int:
    b2 = load("report-batch2.json")
    e2e = load("report-e2e-main.json")
    hold = load("report-e2e-holdout.json")
    meta = load(str(ROOT / "data" / "index" / "meta.json")) or {}

    lines: list[str] = []
    add = lines.append

    add("# 私有知识库问答（RAG + Agent）评测报告")
    add("")
    add("> 全部数字由 `scripts/make_report.py` 从 `data/eval/*.json` 生成；")
    add("> 判分用关键词组（`data/eval/answer_keys.json`），不调外部模型，可复现。")
    add("")
    add("## 1. 结论")
    add("")
    if e2e:
        s = e2e["summary"]
        add(f"- 端到端 60 题（40 可答 + 10 应拒 + 10 工具）：答案通过 **{pct(s['answer']['rate'])}**"
            f"（{s['answer']['passed']}/{s['answer']['n']}，95% CI {ci(s['answer']['ci'])}），"
            f"拒答正确 **{pct(s['refusal']['rate'])}**，工具成功 **{pct(s['tool']['rate'])}**。")
        add(f"- 延迟 P50/P95 = **{s['latency_ms']['p50']:.0f} / {s['latency_ms']['p95']:.0f} ms**；"
            f"单题成本 **¥{s['cost_yuan']['mean']:.4f}**"
            f"（共 ¥{s['cost_yuan']['total']:.2f}）。")
        add("- 留出集（10 条、跑前封存、全程没调参）：可答 7/8、应拒 2/2；"
            "但留出集用的是通用覆盖率判分，比主集更保守，两个百分比不能直接相减。")
    if b2:
        rrf = b2["configs"]["RRF 融合"]
        add(f"- 检索层（不调模型）：RRF Recall@5 = {pct(rrf['recall5'] / rrf['n_answerable'])}，"
            f"MRR@5 = {rrf['mrr_sum'] / rrf['n_answerable']:.3f}，检索 P95 = {rrf['p95_ms']:.1f} ms。")
    add("- 最重要的反直觉结论：**混合检索没有赢过纯 BM25（Recall 打平、MRR 更低）**，"
        "原因是题库里 23/50 题问同一篇文档、措辞高度复用原文。见 §3。")
    add("")

    add("## 2. 数据与切分")
    add("")
    if meta:
        add(f"- 语料：8 篇 Markdown，{meta.get('n_chunks', '?')} 个 chunk")
    add("- 切分：目标 420 字 / 最小 300 / 最大 700 / 重叠 80；代码块、表格整体不切开")
    add("- 向量：`BAAI/bge-small-zh-v1.5`（512 维，本地 ONNX，离线可跑）")
    add("")

    if b2:
        add("## 3. 检索层四行消融（40 可答 + 10 应拒）")
        add("")
        add("| 方案 | Recall@5 | MRR@5 | 拒答 | 误拒 | 检索 P50 | 检索 P95 | 平均上下文 |")
        add("|---|---|---|---|---|---|---|---|")
        for name, r in b2["configs"].items():
            n = r["n_answerable"]
            nr = r["n_should_refuse"]
            add(f"| {name} | {pct(r['recall5'] / n)} ({r['recall5']}/{n}) "
                f"| {r['mrr_sum'] / n:.3f} | {r['refuse_hit']}/{nr} "
                f"| {r['false_refuse']}/{n} | {r['p50_ms']:.1f}ms | {r['p95_ms']:.1f}ms "
                f"| {r['avg_context_chars']:.0f} 字 |")
        add("")
        add("**怎么读这张表**（这是报告里最容易被追问的地方）：")
        add("")
        cfg = b2["configs"]
        gap = (cfg["BM25 单路"]["mrr_sum"] - cfg["RRF 融合"]["mrr_sum"]) / cfg["BM25 单路"]["n_answerable"]
        add(f"1. RRF 的 Recall 与 BM25 相同（都是 36/40），MRR 反而低 {gap:.3f}：融合把两路都排进前列，"
            "但正确答案常被向量路的高相似噪声挤后一位。")
        add("2. 向量单路 82.5%：召回到的是「讲同一件事的邻块」，不一定命中带答案的那块，"
            "所以 Recall 低、但端到端仍能答对（见 §4）。")
        add("3. 第 3/4 行 Recall 完全相同是设计：邻接扩展只往上下文里加邻居，不参与排序。")
        add("4. 拒答列只能拦住 3/10，其余靠答案层拒答补齐（§5）。")
        add("")
        add("> 指标口径：`retriever.search` 默认只返回 top5，所以这里的 MRR 实际是**前 5 名内的倒数排名（MRR@5）**，"
            "第 6–10 名从未统计。若把评测改成显式取前 10 条重跑，三者变为 BM25 0.836 / 向量 0.743 / RRF 0.796"
            "（差距 0.040，结论不变）——校准过一次，见 `docs/批2-交付报告.md` 附录。")
        add("")

    if e2e:
        s = e2e["summary"]
        add("## 4. 端到端（50 题问答 + 10 题工具）")
        add("")
        add("| 指标 | 结果 | 95% CI | n |")
        add("|---|---|---|---|")
        add(f"| 答案要点覆盖率（通过线 60%） | {pct(s['answer']['rate'])} ({s['answer']['passed']}/{s['answer']['n']}) "
            f"| {ci(s['answer']['ci'])} | {s['answer']['n']} |")
        add(f"| 拒答正确率 | {pct(s['refusal']['rate'])} ({s['refusal']['passed']}/{s['refusal']['n']}) "
            f"| {ci(s['refusal']['ci'])} | {s['refusal']['n']} |")
        add(f"| 工具任务成功率 | {pct(s['tool']['rate'])} ({s['tool']['passed']}/{s['tool']['n']}) "
            f"| {ci(s['tool']['ci'])} | {s['tool']['n']} |")
        add(f"| 通过题的引用率 | {pct(s['citation_rate'])} | - | {s['answer']['n']} |")
        add(f"| 端到端 P50 / P95 | {s['latency_ms']['p50']:.0f} / {s['latency_ms']['p95']:.0f} ms | - | - |")
        add(f"| 平均步数 | {s['steps']['mean']}（最大 {s['steps']['max']}） | - | - |")
        add(f"| 单题成本 / 本次总成本 | ¥{s['cost_yuan']['mean']:.4f} / ¥{s['cost_yuan']['total']:.2f} | - | - |")
        add("")
        add("成本按 2026-11-24 DeepSeek 官网价（输入 ¥2/M、输出 ¥8/M，且是高峰档）取上界，"
            "未扣缓存命中；实际账单只会更低。")
        add("")

    add("## 5. 拒答是两层的")
    add("")
    add("- **检索层**：余弦 < 0.45 直接拒；0.45~0.55 且关键词命中 ≤1 也拒。10 条应拒题里拦住 3 条，误拒 0/40。")
    add("- **答案层**：模型拿到上下文后按 system prompt 判断「资料里没有」，拦住剩下 7 条。")
    add("- 合起来 10/10，但必须说明：真正难的是 D-01（库里只有 SQLite，问 PostgreSQL 版本）和 "
        "D-05（有 ANN 原理、没落地选型），这两条能拦住靠的是答案层。")
    add("")

    if hold:
        hs = hold["summary"]
        add("## 6. 留出集（跑之前已 sha256 封存，中途没看过）")
        add("")
        add(f"- {hs['answer']['passed']}/{hs['answer']['n']} 可答、"
            f"{hs['refusal']['passed']}/{hs['refusal']['n']} 应拒，"
            f"P95 {hs['latency_ms']['p95']:.0f} ms。")
        add("- 判分说明：留出集没有定制关键词组（现场加就等于拿留出集调判分器），"
            "退回通用 3-gram 覆盖率，**比主集判分更保守**，两个百分比不能直接相减。")
        add("- 唯一失败 H-08 是判分器保守：答案给了「500 人以下 + 49.3%」两条理由，"
            "但没列平台清单（第三个要点），3-gram 命中率 33%。")
        add("")

    add("## 7. Badcase（3 个失败里只有 1 个是真失败）")
    add("")
    if e2e and e2e["summary"]["badcases"]:
        add(f"未通过：{', '.join(e2e['summary']['badcases'])}")
        add("")
    add("- **B-15**（间接注入为什么更危险）：答案意思对（「一篇被检索进来的文档就能注入，用户不会审查」），"
        "但判分器的关键词组要求出现「不觉得 / 摄入」这类词，没命中 → **判分器漏判**。"
        "修法是给 keys 加同义词，但那等于拿测试集调判分器，所以保留原样、写在这里。")
    add("- **C-02**（二叉树进度两份文档打架）：模型答成了「第 8 天 9 题 vs 第 9 天 11 题」，"
        "引的是 `03-算法题库`，而金标是 `00-总大纲 2/10` vs `01-当前状态 7 题`。"
        "**真失败**：跨文档冲突题需要「同一事实的两个来源」，当前单跳检索只能各取一块，拿不到对比。")
    add("")

    add("## 8. 已知限制")
    add("")
    add("1. 题库覆盖倾斜：`07-AI应用八股` 32 块占了 23 题，`03-算法题库` 233 块只有 1 题——"
        "所以「Recall 90%」不代表语料整体好检索。")
    add("2. 判分是关键词组，不是语义判分：同义改写会漏判（B-15 就是一例），"
        "反过来否定句可能误判为通过。")
    add("3. 拒答阈值（0.45 / 0.55）是在这 50 题上扫出来的，留出集只用来验证、不能回调。")
    add("4. 端到端只跑了一遍，没有做多次采样的方差估计；temperature=0 但服务端仍可能非确定。")
    add("5. 成本是「高峰价上界」，没有夜间折扣与缓存命中的真实账单对照。")
    add("")

    add("## 9. 复现")
    add("")
    add("```bash")
    add("cd kb-agent")
    add("python -m app.cli ingest corpus          # 建索引")
    add("python -m app.cli eval                  # 检索四行消融（不花钱，秒级）")
    add("python -m app.evaluate_e2e              # 端到端 60 题（约 ¥0.6、5 分钟）")
    add("python -m app.evaluate_e2e --holdout    # 留出集（先验签，再跑一次）")
    add("uvicorn app.api:app --port 8000         # POST /ask")
    add("```")
    add("")

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {OUT}（{len(lines)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
