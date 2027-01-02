# DocQuery-AI

**Local retrieval-augmented generation (RAG) for evidence-grounded PDF question answering.** DocQuery-AI combines MiniLM semantic embeddings with BM25 keyword search, reranks candidates with a cross-encoder, and returns answers tied to the original document and page. The FastAPI service adds authenticated workspaces, atomic index publication and bounded concurrency. The reference profile runs offline on CPU and returns verified extracts. CUDA reranking and hosted generation are opt-in.

[![Regression CI](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/workflows/regression.yml/badge.svg?branch=main)](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/workflows/regression.yml)
[![Python 3.12 runtime](https://img.shields.io/badge/Python-3.12-3776AB)](Dockerfile)

[Benchmarks](#key-benchmarks) · [Demo](#application-demo) · [Architecture](#architecture) · [Quick start](#local-cpu-quickstart) · [Evaluation](#evaluation-and-mlops) · [Private deployment status](#limitations-and-deployment-status)

[Phase 8 engineering report](docs/PHASE_8_OPTIMIZATION_REPORT.md) · [Dashboard](docs/PHASE_8_RESULTS.md) · [Reproduce or enable replay](docs/PHASE_8_HANDOFF.md)

**Release decision.** Keep the service private and CPU retrieval as the default. GPU replay passed its efficiency gate. The new 32-pair ranking challenger missed its independent quality gate. Its historical .5233 versus .5228 was inconclusive. The passage reader remains experimental.

## Key benchmarks

Each row compares matched runs. The baselines differ across rows.

| Metric | Baseline | Optimized | Improvement | Benchmark context |
| --- | ---: | ---: | ---: | --- |
| Warm serial retrieval p95 | 50.63 ms | **25.42 ms** | 49.8% lower | Phase 7 Balanced → optional Granite CUDA graph replay. 400 new ArguAna and SCIDOCS queries, zero failures, nDCG@10 .4411 → .4414. Prepared indexes, no HTTP. [Phase 8](docs/PHASE_8_RESULTS.md) |
| False acceptance on supplied paragraphs | 167/305 | **73/305** | 30.8 percentage points lower | Guard → offline reader on 600 reserved SQuAD2 questions. Answerable coverage 73.2% → 89.2%. [Reliability limits](docs/PHASE_8_OPTIMIZATION_REPORT.md) |
| Phase 7 public confirmation nDCG@10 | 0.3052 | **0.4026** | +31.9% | Fast L4 → optional maximum profile on 200 reserved ArguAna and SCIDOCS queries over both full corpora. Paired 95% gain CI [+0.0634, +0.1314]. [Results](evaluation/reports/phase7/confirmation.json) |
| Historical regression nDCG@10 | 0.4426 | **0.5228** | +18.1% | Archived CUDA L4 → maximum on the same 1,271 disclosed SciFact, NFCorpus and FiQA queries. [Results](evaluation/reports/phase7/historical.json) |
| Phase 4C held-out nDCG@10 | 0.4156 | **0.4426** | +0.0270 | CPU L2 INT8 → CUDA L4 FP16 in the original three-domain evaluation. [Results](evaluation/reports/phase4c/retrieval.json) |
| Exact cache-hit HTTP p95 | 196.53 ms | **16.01 ms** | 91.9% lower | CPU L2 INT8 in both arms. Compact snapshot view, 10k passages, four clients, 32 confirmed hits per arm. [Before](evaluation/reports/phase4y/http-cpu-10000.json) · [After](evaluation/reports/phase4y/http-view-10000.json) |
| Uncached HTTP p95 | 253.32 ms | **67.61 ms** | 73.3% lower | L4 DirectML → optional CUDA FP16, 10k passages, one client, 32 successful requests per arm. [DirectML](evaluation/reports/phase4y/http-dml-10000.json) · [CUDA](evaluation/reports/phase4y/http-cuda-10000.json) |
| Uncached HTTP goodput | 5.25 req/s | **31.36 req/s** | 5.97× | Same L4 comparison with four clients and 32 successful requests per arm. [Serving report](docs/PHASE_4Y_OPTIMIZATION_REPORT.md#matched-comparisons) |
| Paced serving completions | 188/390 | **390/390** | 202 more successes | Optional CUDA with generation-scoped lexical caching. Four isolated 10k-passage workspaces, six offered req/s. Successful p95 fell from 4,755 to **108 ms**. [Before](evaluation/reports/phase5b/load-default.json) · [After](evaluation/reports/phase5b/load-scoped.json) |
| Mean unchanged index rebuild | 295.1 ms | **193.2 ms** | 34.5% lower | Eight synthetic PDFs, three repeats. Incremental build reused all eight embeddings. [Publication check](evaluation/reports/phase4x/publication.json) |

**Which profile to use?** The private service still defaults to CPU. For offline CUDA retrieval on trusted PDFs, try **balanced** first. On the public confirmation queries, Granite R2 alone scored 0.3964 nDCG@10 at 42.9 ms warm p95. Adding feedback, technical BM25 and L4 reranking reached 0.4026 at 157.8 ms. That small extra gain was statistically inconclusive. These are serial document searches. [Ranking study](docs/PHASE_7_RETRIEVAL_RESEARCH_REPORT.md) · [Tables and charts](docs/PHASE_7_RESULTS.md) · [Local profiles](docs/PHASE_7_HANDOFF.md)

GPU runs used a local RTX 3050 Laptop GPU with 4 GiB VRAM. The 65-second paced trial included indexing in a fifth workspace and a separate local decoder. A separate burst still rejected 24 of 32 requests. The local suite grew from **78 to 231 passing tests**. [Hardware](evaluation/reports/phase4c/environment.json) · [Original suite](docs/PHASE_1_HANDOFF.md#verification-and-open-work) · [Phase 8 verification](evaluation/reports/phase8/verification.json)

## Application demo

![Streamlit displaying an answer and expandable page evidence for a synthetic PDF](docs/screenshots/cited-answer.png)

The browser demo covers search, page-level citations, document comparison, extractive summaries and table arithmetic. The API demo also exercises workspace isolation, streamed status and final answers, persistence and deletion. [Walkthrough](docs/DEMO.md) · [Comparison screenshot](docs/screenshots/comparison.png) · [Mobile view](docs/screenshots/mobile.png)

## Architecture

PDF answers need both relevant evidence and traceable attribution. Dense retrieval can find paraphrases, while sparse retrieval can recover exact names and terms. Both feed a bounded reranker. Document and page identifiers stay attached to the passages through ranking and verification.

```mermaid
flowchart TD
    U["Trusted PDF upload"] --> V["Validate and queue indexing job"]
    V --> P["PyMuPDF text extraction with optional layout and Tesseract OCR"]
    P --> C["Chunks with document, page and evidence IDs"]
    C --> D["MiniLM embeddings and Chroma HNSW"]
    C --> S["BM25S lexical index"]
    D --> G["Publish immutable workspace generation"]
    S --> G
    A["Bearer-authenticated FastAPI request"] --> Q["Bounded queue and snapshot lease"]
    G --> Q
    Q --> H["Dense and lexical candidate search"]
    H --> F["Reciprocal rank fusion"]
    F --> R["L2 INT8 CPU cross-encoder or optional L4 FP16 CUDA"]
    R --> E["Select workspace-authorized evidence"]
    E --> X["Default extraction and citation verification"]
    E -.-> L["Optional hosted generation with consent and verification"]
    E -.-> K["Experimental evidence-sufficiency scoring"]
    X --> Y["Cited answer or insufficient evidence"]
    L --> Y
    K -.-> X
    Q -.-> M["Stage timings, request traces and Prometheus metrics"]
    G -.-> M
```

Repeat requests can reuse generation-scoped results and scores. The Streamlit interface shares document and retrieval services. The API owns durable workspace state, access controls and background indexing jobs. The [architecture guide](docs/ARCHITECTURE.md) details index publication, verification, inference and evaluation.

### Engineering decisions

- **Retrieve broadly, then rerank.** RRF combines dense and sparse rankings without assuming comparable score scales. On FiQA, dense search found a relevant document on 234 queries where lexical search did not, and lexical search did the same on 33 queries where dense search missed. Across the held-out pool, CPU and CUDA candidate recall at 20 stayed at 0.5012 while reranking improved nDCG. [Candidate analysis](evaluation/reports/phase4c/retrieval.json)
- **Optimize the measured bottleneck.** Cross-encoder pair inference accounted for 95% of wall time in the Phase 4X SciFact CPU profile. L2 INT8 is the CPU reference. The L4 DirectML alternative reduced uncached p95 by 60.5% on that 48-query development slice. Optional L4 CUDA FP16 was evaluated separately for ranking parity and serving. [Profiling and ablations](docs/PHASE_4X_OPTIMIZATION_REPORT.md#diagnosis) · [CUDA validation](evaluation/reports/phase4y/gpu.json)
- **Bound shared resources.** Snapshot leases give readers a consistent view while a new index builds. Incremental indexing reuses eligible embeddings and recalculates lexical statistics. Optional lexical residency evicts only the affected generation during workspace updates. Bounded queues and request deadlines limit resource use under contention. [Workspace lifecycle](backend/workspaces.py) · [Load comparison](docs/PHASE_5B_RELIABILITY_REPORT.md#retrieval-and-load-comparisons)
- **Keep research separate from the reference profile.** Contrastive encoder fine-tuning with hard-negative mining improved some development slices, but cross-domain gains were inconsistent. The retained MiniLM encoder serves the API. Multi-hop corrective retrieval, SPLADE, alternative FAISS indexes, calibrated answerability and local Qwen generation have separate experimental results. [Training](evaluation/reports/phase4y/encoder.json) · [Research matrix](docs/PHASE_4Y_RESEARCH_MATRIX.md)

## Evaluation and MLOps

- **Independent transfer check.** Phase 7 froze configurations before opening the new public judgments. Candidate Recall@20 rose from 0.5533 to 0.6438, and Recall@10 from 0.4545 to 0.5505 versus fast L4. Public datasets can appear in upstream training or evaluation. These results measure retrieval and do not establish answer accuracy. [Research matrix](docs/PHASE_7_RESEARCH_MATRIX.md) · [Commands](docs/PHASE_7_REPRODUCTION.md) · [Audit](evaluation/reports/phase7/audit.json)

- **Retrieval quality.** The held-out BEIR protocol covers full SciFact, NFCorpus and FiQA corpora. It reports candidate recall, Recall@K, Precision@K, mean reciprocal rank and nDCG. Paired bootstrap resampling across the same queries gave a 95% interval of **[0.0195, 0.0345]** for the nDCG@10 gain. The original hybrid scored 0.4962 on the 48-query matched subset, compared with 0.4285 for L2 CPU and 0.5011 for optional L4 CUDA. [Protocol](docs/PHASE_4C_PROTOCOL.md) · [Accuracy–latency chart](docs/phase4c-tradeoff.svg)
- **Answer quality.** On 80 public annotated QA examples, an experimental generation-plus-extraction fallback increased citation recall from 0.405 to 0.506 while answerable coverage fell from 96.4% to 76.8%. Correctness, faithfulness proxies, unsupported answers and abstention are reported separately. The calibrated reader was evaluated on a separate 600-example passage-scoped cohort and remains experimental. [QA evidence](evaluation/reports/phase4c/qa.json) · [Answerability](evaluation/reports/phase5b/answerability.json)
- **Regression and operations.** Dataset fingerprints, pinned model profiles, deterministic quality gates and optional local MLflow tracking make comparisons auditable. CI runs offline retrieval and API checks, Streamlit smoke tests and a real-model Docker lifecycle check. Operator endpoints expose latency histograms, queue rejections and bounded request traces. Synthetic robustness checks cover malformed PDFs, document instructions, workspace denial, delete races and recovery. [Evaluation gates](docs/PHASE_5A_ENGINEERING_REPORT.md#evaluation-gates-and-provenance) · [Operations](docs/PHASE_5A_HANDOFF.md) · [Robustness results](evaluation/reports/phase5b/challenge.json)

The [engineering report](docs/FINAL_ENGINEERING_REPORT.md), [benchmark dashboard](docs/phase6-benchmarks.html) and [machine-readable ledger](evaluation/reports/phase6/consolidated.json) include workload, sample size, artifact provenance and reproduction commands. The [résumé metrics](docs/RESUME_METRICS.md) and [interview guide](docs/TECHNICAL_INTERVIEW_GUIDE.md) map portfolio claims to the same evidence.

<details>
<summary>Matched SciFact accuracy–latency chart</summary>

![Mean nDCG at 10 versus warm p95 on 16 held-out SciFact queries for original hybrid, CPU, and optional CUDA](docs/phase4c-tradeoff.svg)

</details>

## Technology stack

| Area | Implementation |
| --- | --- |
| Application | Python 3.12, FastAPI REST API and server-sent events, Streamlit UI |
| Document processing | PyMuPDF, optional Tesseract OCR, tiktoken, page and cell evidence |
| Machine learning and retrieval | FastEmbed MiniLM, ChromaDB HNSW approximate nearest-neighbor search, BM25S, RRF, MiniLM cross-encoder |
| Inference | ONNX Runtime with INT8 CPU scoring, optional PyTorch CUDA FP16, measured DirectML profile |
| Persistence and serving | SQLite workspace and job state, versioned indexes, scoped caches, bounded queues |
| Evaluation and operations | NumPy, ir-measures, optional local MLflow, pytest, Ruff, Docker, GitHub Actions, Prometheus metrics |

## Local CPU quickstart

Use Bash on Linux x86-64 with CPython 3.12 and libgomp. The asset step downloads checksum-verified public models and tokenizer files into ignored local storage. The demo uses synthetic PDFs and requires no external credentials.

```bash
git clone https://github.com/rsharma2be23-cloud/DocQuery-AI.git
cd DocQuery-AI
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

### Start FastAPI

Generate a local bearer credential in the same shell. Keep it private.

```bash
export DOCQUERY_TOKENS="$(python -c 'import json,secrets; print(json.dumps({"demo":secrets.token_hex(32)}))')"
export DOCQUERY_DATA="$PWD/.phase1/demo"
export RAG_PDF=auto
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
```

Check `/ready`. Use the [authenticated API walkthrough](docs/PHASE_5B_HANDOFF.md#private-pdf-walkthrough) to upload a PDF, start indexing, wait for the job and call `/v1/answer`. The API reference is available at `/docs` on the local instance.

### Open Streamlit

Keep the model environment variables above. The UI lock has a separate Pillow version.

```bash
python3.12 -m venv .phase1/ui
source .phase1/ui/bin/activate
python -m pip install -r requirements-ui.txt
python -m evaluation.phase6.demo --samples .phase1/6/sample
RAG_PDF=auto python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8616 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8616` and follow the [demo walkthrough](docs/DEMO.md#walk-through-the-browser). Hosted Groq text or OpenAI vision calls require explicit configuration and opt-in. They transfer selected content and may incur charges. [Hosted options](docs/STREAMLIT.md)

### Docker and optional CUDA

In the CPU API environment, run the same real-model container check used by CI. Use a disposable Docker environment with port 8000 and the fixture container and volume names available.

```bash
docker build --tag docquery-ci .
python -m evaluation.phase5b.container
```

For CUDA, prepare the separate [pinned Windows CUDA environment and cached L4 model](docs/PHASE_4Y_HANDOFF.md#reproduction-environment), then set `RAG_RANKER=L4-cuda` before starting the API. Run readiness and check the active profile before measuring. Initialization failure can fall back to L2 INT8 and emit `cuda_fallback`.

## Reproduce and test

| Goal | Command and prerequisites |
| --- | --- |
| Rebuild the dashboard from archived JSON | `python -m evaluation.phase6.benchmarks` in a disposable checkout |
| Measure representative uncached CPU retrieval | `python -m evaluation.phase5b.container --native` with the CPU API environment and port 8000 free |
| Reproduce the matched 10k-passage HTTP benchmark | `python -m evaluation.phase4y.serve 10000 view` after [preparing the fixture and CPU profile](docs/PHASE_4Y_HANDOFF.md#reproduction-environment) |
| Run the complete local suite | `python -m pytest -q tests -ra` in the [prepared test environment](docs/PHASE_6_HANDOFF.md#reproduce-verification) |
| Run the offline and container CI checks | See the dependency setup and exact commands in [Regression](.github/workflows/regression.yml) |

## Repository map

| Path | Contents |
| --- | --- |
| [`backend/`](backend) · [`frontend/`](frontend) | API, workspace lifecycle, RAG services and Streamlit |
| [`evaluation/`](evaluation) · [`evaluation/reports/`](evaluation/reports) | Benchmarks, experiment runners and source measurements |
| [`tests/`](tests) · [`Dockerfile`](Dockerfile) | Automated tests and private CPU container |
| [`docs/`](docs) | Architecture, evaluation protocols, phase handoffs and demo captures |

## Limitations and deployment status

**Private local evaluation only.** Use loopback and trusted PDFs. The API lock has nine known unresolved CVEs, and the [UI lock](evaluation/reports/phase6/ui-security-review.json) has separate advisory findings. The default guard falsely accepted **166 of 300** unanswerable questions in a passage-scoped study. High-load bursts still cause HTTP 429s. Real-model Docker verification covers neural retrieval and extractive answers. Generative inference in Docker remains unverified. The project has **0 of 1,000** target human-reviewed questions. Public benchmark judgments and synthetic test cases are tracked separately. [Risk register](docs/PHASE_5B_SECURITY.md) · [Evaluation limitations](docs/FINAL_ENGINEERING_REPORT.md#answers-and-dataset-provenance)

No software license is declared in this repository.
