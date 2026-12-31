# DocQuery-AI

A private PDF search and question-answering service. Upload a trusted PDF, build a local index, and trace each extracted sentence back to a page. The FastAPI path runs on CPU without a hosted model key. Optional CUDA accelerates reranking.

**Release status · private evaluation only.** Nine unresolved dependency advisories and false answers on missing evidence block a public release. Check the cited page before relying on a result.

[Evaluation report](docs/PHASE_5B_RELIABILITY_REPORT.md) · [Setup and operations](docs/PHASE_5B_HANDOFF.md) · [Security](docs/PHASE_5B_SECURITY.md) · [Historical Streamlit UI](docs/STREAMLIT.md)

## How it works

```mermaid
flowchart LR
    C[Authenticated client] --> A[Workspace and queue limits]
    A --> I[PDF parse and chunk]
    I --> P[Publish immutable index generation]
    A --> Q[Query with snapshot lease]
    P --> Q
    Q --> D[MiniLM and local Chroma]
    Q --> B[BM25S]
    D --> F[Reciprocal rank fusion]
    B --> F
    F --> R[Cross-encoder reranker]
    R --> V[Source and conflict checks]
    V --> O[Cited extraction or abstention]
```

## Local CPU quickstart

Use CPython 3.12 on Linux x86-64 with libgomp installed. From the repository root, create a fresh environment. The first run downloads pinned public assets into ignored storage. Leave port 8000 free.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-api.txt
python -m evaluation.phase5b.assets
export RAG_ARTIFACTS="$PWD/.phase1/5b/models/phase2" RAG_RANKER=L2-int8
export FASTEMBED_CACHE_PATH="$PWD/.phase1/5b/models/fastembed"
export TIKTOKEN_CACHE_DIR="$PWD/.phase1/5b/models/tokens"
export HF_HUB_OFFLINE=1 PYTHON_DOTENV_DISABLED=1 ANONYMIZED_TELEMETRY=False
export RAG_CACHE=off OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
python -m evaluation.phase5b.container --native
```

The demo starts a temporary loopback service, uploads a generated two-page PDF, checks the answer **92 percent accuracy** against page 2, verifies workspace denial, times 24 uncached searches and deletes the document. A failed assertion indicates a failed check.

For a persistent private instance, generate a local bearer token in the same shell. Keep it out of logs and version control. Use the [API walkthrough](docs/PHASE_5B_HANDOFF.md#private-pdf-walkthrough) from a second terminal with the same credentials.

```bash
export DOCQUERY_TOKENS="$(python -c 'import json,secrets; print(json.dumps({"demo":secrets.token_hex(32)}))')"
export DOCQUERY_DATA="$PWD/.phase1/demo"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
```

## Evidence at a glance

|Workload|CPU|Optional CUDA|
|---|---:|---:|
|[Held-out retrieval](evaluation/reports/phase4c/retrieval.json), pooled nDCG@10 over 1,271 questions|.4156|.4426|
|[10k passages](evaluation/reports/phase4c/http-cpu-10000.json), single client uncached p95|392 ms|[64 ms](evaluation/reports/phase4c/http-cuda-10000.json)|
|Same HTTP fixture, 32 confirmed cache hits per engine, p95|14 ms|17 ms|

The [new answerability study](evaluation/reports/phase5b/answerability.json) tested 600 public examples with the paragraph supplied. The default preview answered 166 of 300 unanswerable questions. A separately trained experimental reader reduced that to 95. It remains outside the API. For multi-workspace throughput, queue rejections and real-model Docker results, see the [matched comparisons](docs/PHASE_5B_RELIABILITY_REPORT.md).

The optional [Streamlit workflow](docs/STREAMLIT.md) can send data to hosted providers and incur charges. The private demo requires neither. No software license is declared.
