# 部署清单（Dockerfile 已就绪，但**本机没有 Docker，构建未实测**）

> 诚实说明：这台机器上 `docker` 命令不存在，所以 `Dockerfile` 是"按规格写、逐行进过逻辑检查"的状态，
> 没有跑过一次真实构建。面试被问"部署过吗"，正确答法是"写了 Dockerfile 但下载模型那段还没验证"，
> 不要答"部署过"。

## 1. 构建前必须确认的 4 件事

| # | 检查项 | 怎么确认 | 不满足会怎样 |
|---|---|---|---|
| 1 | 有 LLM API key | `grep DEEPSEEK_API_KEY .env` | `/ask` 返回 502（`LLMError -> 502`），检索与 `/health` 仍正常 |
| 2 | 构建机可访问 pypi 镜像与 modelscope | `curl -I https://pypi.tuna.tsinghua.edu.cn/simple` | `pip install` 或 `fetch_model.py` 卡死，构建超时 |
| 3 | 容器内存 ≥ 1.5 GB | `docker run --memory=1.5g` | onnxruntime 加载 95MB 模型时 OOM，进程被 kill |
| 4 | 8000 端口未被占用 | `netstat -ano \| findstr :8000` | 容器起不来，日志报 `address already in use` |

## 2. 构建与启动

```bash
cd kb-agent
docker build -t kb-agent:0.1 .
# 构建过程里有两件耗时的事：装依赖（约 2 分钟）、fetch_model + ingest（约 1 分钟）

docker run -d --name kb -p 8000:8000 \
  -e DEEPSEEK_API_KEY=sk-xxxx \
  -e DEEPSEEK_MODEL=deepseek-chat \
  kb-agent:0.1

curl -s http://127.0.0.1:8000/health
# {"status":"ok"}
```

**为什么把 `ingest` 放进镜像**：索引 1.4MB、向量化 17 秒。放在启动脚本里，容器每次冷启动都多等 17 秒；
放在构建期，容器起来就是热态。代价是语料一变就得重新构建——演示场景值得。

**为什么显式 `-e DEEPSEEK_API_KEY`**：`.env` 已被 `.dockerignore` 排除，镜像里没有密钥（这是故意的：
镜像会push到 registry，密钥进了层就洗不掉）。

## 3. 上线后自检（3 条）

```bash
# 1) 知识库类问题：应带 citations
curl -s -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"为什么混合检索要加关键词那一路"}' | head -c 400

# 2) 账本类问题：应调 query_ledger 并给出 1491.5
curl -s -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"2026 年 11 月一共花了多少"}'

# 3) 无关问题：应 refused=true
curl -s -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"今天南京天气怎么样"}'
```

三条都符合预期，才算"部署可用"。

## 4. 成本与滥用开关（演示阶段建议全开）

- 单次约 ¥0.008–0.01，60 题全跑约 ¥0.6。演示时建议设 `--max-request` 上限或前置 Nginx `limit_req`。
- 没有鉴权：**不要长期开在公网**。只在本机/内网演示，或加一层 basic auth。
- `temperature=0` 不等于完全确定，同一问题两次答法可能不同（成本与延迟也会浮动 ±15%）。

## 5. 回滚

```bash
docker stop kb && docker rm kb
docker run -d --name kb -p 8000:8000 -e DEEPSEEK_API_KEY=$KEY kb-agent:0.0
```

镜像打 tag 时别用 `latest`：出问题要能一键切回上一个可用版本。

## 6. 没做的（写清楚，别让人以为做了）

- 没有 HTTPS、没有域名、没有 CI（GitHub Actions 未配）。
- 没有持久化卷：容器重建后 `data/ledger/demo.db` 里的记账数据回到种子状态。
- 没有监控与告警：只有 `/health` 探活。
- 没有压测：并发 10 以上会怎样没测过（fastembed 是 CPU 单进程，瓶颈大概率在这里）。
