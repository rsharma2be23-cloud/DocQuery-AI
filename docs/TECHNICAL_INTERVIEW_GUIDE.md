# DocQuery-AI technical interview guide

Start with the [architecture](ARCHITECTURE.md) and the [benchmark ledger](FINAL_ENGINEERING_REPORT.md). Explain the deployed path before describing research variants.

## Design decisions

**Why two retrieval branches?** Dense MiniLM embeddings represent latent similarity and can retrieve paraphrases. BM25S weights term matches with inverse document frequency and length normalization. It tends to help with exact acronyms, measurements and names. In the FiQA analysis, dense search found positives missed by lexical search and the reverse also occurred. [Candidate evidence](../evaluation/reports/phase4c/retrieval.json)

**How does Chroma HNSW trade exactness for latency?** A hierarchical proximity graph explores a small subset of vectors. Search depth, construction depth and graph degree trade query work, memory, build time and recall. The separate FAISS prototype measured overlap against exact top-ten vectors. Its low ANN latency was accompanied by weaker overlap at scale, and that result excludes embedding, lexical retrieval and reranking. [Scale](../evaluation/reports/phase4y/hnsw100000.json)

**Why reciprocal rank fusion?** Dense distances and BM25 scores are on different scales. RRF sums terms of the form `1 / (k + rank)` across ranked lists, favouring candidates supported near the top of either. A bounded cross-encoder then reads query and passage jointly and scores relevance. This can improve the order of candidates that are already present. [Search implementation](../backend/services/retrieval.py) · [Reranker ablation](../evaluation/reports/phase4c/retrieval.json)

**How did CUDA improve latency?** The optional L4 reranker batches query/passage pairs and runs an FP16 forward pass on a local GPU. Input pairs are ordered by token length to limit padding. CPU runs L2 INT8 by default in the private CPU configuration. The parity experiment held the L4 model family and data fixed across DirectML and CUDA. The production-profile comparison changes model depth as well as backend. [GPU measurements](../evaluation/reports/phase4y/gpu.json) · [Inference](../backend/services/inference.py)

## Training and evaluation

**What did hard-negative training change?** The Phase 4Y encoder experiment mined credible but nonrelevant candidates from search, used contrastive training over positives and negatives, and updated the top two MiniLM blocks. A teacher score difference was used in the distillation arm. Loss decreased, but improvements on science failed to transfer consistently to nutrition and finance. Production embeddings stayed unchanged. [Training](../evaluation/reports/phase4y/encoder.json) · [Method](PHASE_4Y_OPTIMIZATION_REPORT.md#embedding-training-and-transfer)

**Why calibrate the answerability reader separately?** The reader compares the best context span against a no-answer score. Fitting a logistic mapping on a separate article partition and imposing a positive coverage constraint reduced the temptation to optimize by abstaining on everything. The final 600-case evaluation supplied annotated paragraphs and did not test missing retrieval evidence. Coverage, false acceptance and calibration all matter. [Split](../evaluation/reports/phase5b/split.json) · [Calibration](../evaluation/reports/phase5b/calibration.json)

**Which metrics answer which questions?** Recall measures lost relevant records, reciprocal rank measures how quickly the first relevant record appears, and nDCG rewards useful items near the top with graded gain. Candidate recall distinguishes retrieval misses from reranker misses. Pair-bootstrap resampling preserves query alignment across runs. Holdouts stay frozen. Public annotations and synthetic fixtures have separate provenance. The 1,000-question project human-review objective remains unmet. [Protocol](PHASE_4C_PROTOCOL.md) · [Provenance](../evaluation/reports/phase4c/leakage.json)

**How do you evaluate hallucinations if answers are extractive?** Verbatim output can still be semantically wrong. The verifier checks authorized identity, page and span, unit/number conflicts, instructions and some explicit premise mismatches. The two remaining synthetic failure modes illustrate ambiguity and wrong relations. Public negative labels measure false acceptance. Reference-bearing sentences measure an approximate support outcome. [Challenge](../evaluation/reports/phase5b/challenge.json) · [Answerability](../evaluation/reports/phase5b/answerability.json)

## Reliability and infrastructure

**How did cache tuning help concurrent serving?** Exact result caching and pair-score caching can skip work for repeated inputs. The Phase 5B load runs turned these off to isolate lexical index residency. A two-entry cache thrashed under four active indexes, and unrelated workspace writes evicted all resident entries. Workspace-generation keys, a bounded optional cache and scoped invalidation removed that churn in the measured run. [Scoped load](../evaluation/reports/phase5b/load-scoped.json)

**Why keep both rejection counts and latency?** Under overload, a 429 can arrive faster than a real retrieval. Mixing it into a latency percentile hides queue pressure. Count offered, completed, succeeded, rejected and timed-out requests, then report latency by population. The strongest short paced run succeeded on all requests, while a separate burst rejected most attempts. [Paced and burst evidence](../evaluation/reports/phase5b/load-scoped.json)

**What happens during a deletion or failed build?** Readers lease a published generation. Publication waits for active and late native branch readers. A successful replacement switches the active pointer atomically. Failed builds preserve the prior index. Deletion rebuilds retained evidence before the deleted document's references are retired. [Snapshot leases](../backend/services/snapshots.py) · [Recovery](../evaluation/reports/phase5b/recovery.json)

**How would you guard a release?** CI uses deterministic offline tests, ranked fixture gates, model-backed container checks and stable citation cases. Richer evals archive model and dataset versions with output JSON and optional MLflow. Operational counters distinguish queue, retrieval branch, reranking, verification and indexing stages. Bounded trace retention limits overhead. Promotion still needs a qualified workload, model parity and a risk review. [Gates](../evaluation/reports/phase5a/regression-gate.json) · [Deployment notes](PHASE_5B_HANDOFF.md)

## Challenging follow-ups

- **If CUDA initialization fails, do rankings stay identical?** The verified fallback switches profiles to CPU L2 INT8. Ranking can change because the model differs. Compare with the reference CPU profile and inspect the fallback event.
- **Could a correct citation still answer the wrong fact?** Yes. The founder fixture accepted an authentic sentence about a visitor. Source identity proves attribution, while relevance and entailment require separate checks.
- **Does the 100k prototype prove full-system scale?** It times ANN with mostly synthetic vectors. Exact overlap dropped to 71.6%, and reranking and HTTP change the total cost. Preserve the measured deployment index.
- **Why was the faster CPU profile worse on the matched legacy ranking?** The cross-encoder changed, so query processing became faster while ranking some examples less accurately. Report both outcomes.
- **Why restrict deployment after security checks passed?** The checks exercise particular controls. The transitive runtime still has nine unresolved CVEs, and the present service uses private trusted-input assumptions. [Security review](../evaluation/reports/phase6/security-review.json)
- **What would need verification before promoting generated answers?** Human evidence judgments on an independent cohort, multi-document and numerical robustness, explicit abstention error rates, safe provider boundaries, and container and load checks of the actual generation path. Phase 5B Docker validated extracted answers with genuine retrieval models.
