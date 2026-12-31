# DocQuery-AI

A private PDF search and question-answering service for readers who need to know which page supports an answer. DocQuery-AI combines semantic and keyword search, reranks the results locally and cites the original PDF pages. The FastAPI path runs on CPU without a hosted model key. Optional CUDA accelerates reranking.

**Release status · private evaluation only.** Nine unresolved dependency advisories and false answers on missing evidence block a public release. Check the cited page before relying on a result.

[Engineering report](docs/FINAL_ENGINEERING_REPORT.md) · [Benchmarks](docs/phase6-benchmarks.html) · [Architecture](docs/ARCHITECTURE.md) · [Security](docs/PHASE_5B_SECURITY.md)

![Actual Streamlit answer with expandable page evidence from a synthetic PDF](docs/screenshots/cited-answer.png)

The [comparison screenshot](docs/screenshots/comparison.png) and [mobile screenshot](docs/screenshots/mobile.png) use the same generated sample documents. The durable API supports PDF jobs, workspace authorization, evidence lookup, comparison, summary, constrained table arithmetic, streamed status and answers, and document deletion.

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
python -m evaluation.phase6.demo
```

The demo runs the private API in a temporary directory and checks two generated PDFs, citation lookup, comparison, table arithmetic, abstention, persistence and deletion. The [demo walkthrough](docs/DEMO.md) includes the browser command, fixture inputs and expected caveats.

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

The optional scoped CUDA cache completed 390/390 requests at six offered queries per second in a 65-second mixed-workload trial. A separate burst still rejected 24/32 attempts. See the [matched load runs](evaluation/reports/phase6/consolidated.json) for workload and hardware details.

## Stack and verification

Python 3.12, FastAPI, Streamlit, PyMuPDF, FastEmbed, ChromaDB, BM25S, ONNX Runtime and optional PyTorch CUDA. SQLite stores workspace and job state. GitHub Actions runs offline regression tests, a private Docker lifecycle smoke and a real-model native/container comparison.

```bash
python -m evaluation.phase6.benchmarks
python -m pytest -q tests -ra
```

The benchmark command reads archived JSON. For full regression dependencies use the [verification handoff](docs/PHASE_6_HANDOFF.md). The [evaluation protocol](docs/PHASE_4C_PROTOCOL.md) explains the held-out workload and paired statistics. The [optional hosted Streamlit guide](docs/STREAMLIT.md) describes consent and possible charges. No software license is declared.
