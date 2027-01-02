# DocQuery-AI architecture

The private FastAPI service is the durable path. The Streamlit app shares parsing, indexing and retrieval services but keeps the active snapshot and conversation in the browser session. The API owns workspace credentials, durable job state, deletion, streaming and monitoring. Each data root has one API owner. [API entry point](../backend/main.py) · [Streamlit entry point](../frontend/app.py)

## End-to-end pipeline

```mermaid
flowchart LR
  P[Trusted local PDF] --> X[Extract page text and optional layout]
  X --> C[Page-aware chunks and evidence IDs]
  C --> I[Dense and lexical generation]
  I --> S[Workspace snapshot]
  Q[Scoped question] --> S
  S --> R[Hybrid retrieval]
  R --> V[Verify evidence]
  V --> A[Cited extraction or abstention]
```

## Hybrid retrieval and reranking

```mermaid
flowchart LR
  Q[Question] --> E[MiniLM query vector]
  Q --> K[Query terms]
  E --> D[Embedded Chroma HNSW]
  K --> B[BM25S sparse index]
  D --> F[Equal-weight reciprocal rank fusion]
  B --> F
  F --> R[Cross-encoder over bounded candidates]
  R --> M[Ordered passages and diagnostics]
```

RRF uses ranks from branches with different score scales. The reranker can improve order only within the candidate set. A degraded branch can surface on retrieval-only endpoints. The private answer path fails closed on incomplete retrieval. [Retrieval orchestration](../backend/services/retrieval.py)

## Evidence and answers

```mermaid
flowchart TD
  Q[Question and scoped snapshot] --> T{Supported complete table query}
  T -->|Yes| C[Decimal calculation and cell citations]
  T -->|No| E[Retrieve authorized passages]
  E --> A[Default verbatim sentence selection]
  E --> H[Optional hosted answer with consent]
  A --> V[Source identity and conflict checks]
  H --> V
  V -->|Accepted| P[Cited response]
  V -->|No verified evidence| N[Insufficient evidence]
```

A source match establishes attribution. Semantic relevance, implicit negation and ambiguity still need separate checks. SSE conveys processing status and the final verified answer. The local Qwen and trained reader runs are evaluation paths. [Answer routes](../backend/answers.py) · [Verification](../backend/services/verification.py)

## CPU and optional CUDA

```mermaid
flowchart LR
  P[Query and candidate pairs] --> O[Length-ordered batches]
  O --> CPU[L2 INT8 CPU reference]
  O --> GPU[Optional L4 FP16 CUDA]
  GPU -->|Initialization failure| CPU
  CPU --> S[Rank scores]
  GPU --> S
```

Embedding remains on CPU in both documented profiles. CUDA uses a local pinned checkpoint and separate environment. CPU fallback may change rankings because the models differ. [Inference implementation](../backend/services/inference.py) · [Profiles and rollback](PHASE_5B_HANDOFF.md#runtime-profiles)

## Ingestion and publication

```mermaid
flowchart LR
  U[Scoped PDF upload] --> J[Bounded indexing job]
  J --> P[Parse and chunk]
  P --> R[Identity check and optional reuse]
  R --> D[New vector index]
  R --> L[Fresh lexical statistics]
  D --> W[Publication waits for leased readers]
  L --> W
  W --> A[Atomic active generation switch]
  A --> C[Retire prior generation]
```

A failed build keeps the previous successful generation. Deletion rebuilds from retained inputs and invalidates stale evidence. Stop the owner to make a consistent backup. [Workspace lifecycle](../backend/workspaces.py)

## Evaluation and MLOps

```mermaid
flowchart LR
  F[Versioned fixture and pinned configuration] --> G[Offline quality gates]
  C[Challenger] --> G
  G --> A[JSON and optional local MLflow]
  A --> R[Manual promotion decision]
  H[Frozen held-out datasets] --> B[Independent evaluation]
  B --> A
```

Deterministic fixtures catch regressions in CI. Public labeled cohorts and paired benchmarking quantify quality and speed separately. Development data drives candidate selection. [Gates and provenance](PHASE_5A_HANDOFF.md#reproduction) · [Held-out protocol](PHASE_4C_PROTOCOL.md)

## Serving and observability

```mermaid
flowchart LR
  A[Authenticated workspace] --> B[Bounded request admission]
  B --> L[Snapshot lease]
  L --> R[Retrieval and answer]
  B --> J[Bounded indexing jobs]
  R --> S[Stage telemetry]
  J --> S
  S --> M[Operator Prometheus and JSON]
```

The service counts queue rejections separately from successful requests. Telemetry carries stage names and generated request IDs and keeps a bounded trace ring. Cancellation is cooperative around native calls. [Operations](PHASE_5A_HANDOFF.md#operator-decisions-and-recovery)

## Optional offline PDF retrieval

The [Phase 7 local command](../backend/quality.py) accepts only explicitly selected trusted PDFs. Use it from a repository checkout with the cached CUDA overlay and the [pinned models](PHASE_7_REPRODUCTION.md). It checks the published confirmation gate, runs the existing parser inside an isolated temporary generation, applies page-local chunking, deduplicates identical files by content hash and returns original chunks with document, page and chunk IDs. The command keeps the private text and vectors in memory. Intermediate parser files use the temporary directory. Terminal output contains document evidence and should stay private.

|Mode|Retrieval and scoring|Deployment boundary|
|---|---|---|
|Existing fast service|MiniLM + Chroma + BM25 + RRF, then L2 INT8 or optional L4 FP16|Unchanged authenticated workspace service, caches and admission limits|
|Balanced|Normalized Granite R2 vectors and exact cosine top 20|Explicit local command with CUDA|
|Maximum|Granite and centroid feedback fused with technical BM25, then top 50 rescored with 15% L4|Explicit local command with CUDA|

The [snapshot](../backend/services/quality_ranking.py) accepts one authorized corpus and rejects concurrent calls on that instance. It checks a 15-second deadline between stages. Native inference cannot be interrupted mid-kernel. Parsing and indexing are outside that search timer. The command caps input at 16 files, 32 MiB each and 4,096 chunks. Use small trusted files. It creates no network route, uses no hosted generation and makes no silent model substitution. The [measured BEIR profiles](PHASE_7_RESULTS.md) use a larger offline benchmark snapshot and rank whole documents. Their scores and timings do not measure private-PDF QA or workspace traffic.

## Phase 8 optional GPU retrieval

The private API and Streamlit both enter [hybrid_search_with_diagnostics](../backend/services/retrieval.py) inside a context-local immutable index generation. An operator can set RAG_RETRIEVAL_PROFILE=replay in a CUDA checkout. The default standard path retains existing MiniLM, BM25 and cross-encoder behavior. Existing explicit routing policies take precedence. The hosted answer path, evidence verification and credential checks are unchanged.

[Replay search](../backend/services/replay_search.py) reads chunks and aligned metadata from the current validated lexical store. It never loads a benchmark corpus for a user request. A one-entry, 16 MiB cache with 900-second expiry holds only the matrix, keyed by generation path, profile, model revision and ordered text digest. Generation eviction removes it. Index publication and deletion remain owned by the workspace. Persistent CPU artifacts survive a cold restart and the optional matrix rebuilds in memory. No private embedding files are written.

The encoder verifies its model digest and the published efficiency receipt. A process lock serializes access to mutable [graph buffers](../evaluation/phase8/replay.py). Capture uses 32, 128 or 512 padded tokens. A normalized CPU matrix product and stable top-k map directly to original metadata, followed by existing parent expansion and document authorization. Replay bypasses exact and semantic result caches. Unsupported sizes, contention, missing runtime or device failures fall back to the standard pipeline with a diagnostic flag. The standard pipeline must itself be configured for CPU to provide CPU fallback. Cold setup and concurrent fallback can be expensive. Keep the optional profile local, with at most 4,096 chunks and top-k up to 20. The experimental benchmark queue, graph traversal, trained adapters, decoder and reader are outside this path.

[Configuration and rollback](PHASE_8_HANDOFF.md) · [PDF and isolation check](../evaluation/reports/phase8/pdf.json) · [Evaluation boundaries](PHASE_8_OPTIMIZATION_REPORT.md)
