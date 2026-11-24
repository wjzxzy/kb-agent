# 只用 CPU、镜像小：不装 CUDA，模型文件在构建时从 ModelScope 拉（比 HuggingFace 快 300 倍）
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    HF_ENDPOINT=https://hf-mirror.com

WORKDIR /app

# 先装依赖，利用层缓存：改代码不会重装包
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷代码与语料
COPY app/ app/
COPY corpus/ corpus/
COPY scripts/ scripts/
COPY pytest.ini .

# 模型文件在构建时下载（ModelScope 约 5 MB/s；HuggingFace 在此网络下不可用）
RUN python scripts/fetch_model.py

# 索引在构建时建好：容器启动就是热态，第一次请求不用等 17 秒向量化
RUN python -m app.cli ingest corpus

EXPOSE 8000
# 演示账本在 data/ledger 下，容器里用临时卷即可（真实场景应挂卷）
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
