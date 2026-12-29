FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DOCQUERY_DATA=/var/lib/docquery RAG_ARTIFACTS=/opt/docquery-models/phase2 \
    HF_HOME=/opt/docquery-models/hf FASTEMBED_CACHE_PATH=/opt/docquery-models/fastembed \
    TIKTOKEN_CACHE_DIR=/opt/docquery-models/tokens HF_HUB_OFFLINE=1 \
    RAG_RANKER=L2-int8 PYTHON_DOTENV_DISABLED=1 ANONYMIZED_TELEMETRY=False \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 docquery && useradd --uid 10001 --gid 10001 --no-create-home docquery \
    && mkdir -p /var/lib/docquery /opt/docquery-models \
    && chown docquery:docquery /var/lib/docquery /opt/docquery-models
WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install -r requirements-api.txt
COPY backend ./backend
USER 10001:10001
EXPOSE 8000
VOLUME ["/var/lib/docquery"]
HEALTHCHECK --interval=30s --timeout=5s CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=3).close()"]
CMD ["uvicorn","backend.main:app","--host","0.0.0.0","--port","8000","--no-access-log","--no-proxy-headers","--limit-concurrency","24"]
