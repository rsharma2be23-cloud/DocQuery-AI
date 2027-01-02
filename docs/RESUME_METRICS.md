# DocQuery-AI résumé metrics

Use bullets you can explain, and retain their workload qualifiers. The system is a private engineering project. GPU acceleration and multi-workspace lexical residency are optional. The trained reader and the FAISS scale experiment remain research results.

## Phase 8 candidates ranked by technical significance

Select a few relevant bullets. All results are local experiments. Retain the workload and qualification in each claim.

1. Halved warm serial retrieval p95 from 50.63 to 25.42 ms with Granite CUDA graphs on an RTX 3050, preserving nDCG@10 within .001 over 400 reserved queries with no failures. [Matched retrieval](../evaluation/reports/phase8/retrieval.json)
2. Reduced false acceptance from 167 to 73 of 305 impossible questions while raising answerable coverage from 73.2% to 89.2% with calibrated span verification on 600 SQuAD2 questions with supplied paragraphs. [Predictions](../evaluation/reports/phase8/I-qa.json)
3. Built a bounded GPU batching prototype that scaled local retrieval from 159 to 319 requests/s at one versus eight clients over 3,633 documents, completing 384/384 attempts across three loads. [Queue experiment](../evaluation/reports/phase8/G.json)
4. Increased retrieval of both supporting documents from 61/96 to 77/96 with title links and personalized diffusion on HotpotQA distractor sets. [Multi-hop evidence](../evaluation/reports/phase8/F.json)
5. Built a 408,392-vector late-interaction index and reduced array storage from 157 to 39 MB with an absolute .0019 nDCG@10 loss on 64 NFCorpus development questions. [MaxSim](../evaluation/reports/phase8/B.json)
6. Implemented a query-adaptive router that scheduled 800 versus 8,000 reranker pairs in held-domain replay, identifying quality regressions in all three domains before deployment. [Routing](../evaluation/reports/phase8/C.json)
7. Evaluated five retrieval profiles on 400 locked queries with paired bootstrap tests, rejecting a 32-pair challenger after 30 wins, 311 ties and 59 losses against the prior maximum profile. [Independent evaluation](../evaluation/reports/phase8/confirmation.json)
8. Trained 24,576 query-side LoRA parameters against a frozen retrieval teacher across two seeds and rejected the adapters after both reduced scientific retrieval quality. [Seed 43](../evaluation/reports/phase8/D-43.json) · [Seed 97](../evaluation/reports/phase8/D-97.json)
9. Benchmarked exact and compressed CUDA retrieval over 57,638 finance documents, measuring .90 ms vector-search p95 and 98.44% top-ten overlap for FP16. [Vector probe](../evaluation/reports/phase8/G.json)
10. Integrated optional GPU retrieval into the shared PDF search service, verified two-document isolation and deletion, and ran 231 passing regression tests. [PDF lifecycle](../evaluation/reports/phase8/pdf.json) · [Test receipt](../evaluation/reports/phase8/verification.json)

## Phase 7 candidates ranked by technical significance

Pick one or two complementary bullets. The 200-query public confirmation and 1,271-query disclosed regression are separate cohorts. These retrieval results do not measure answer correctness.

1. **Improved nDCG@10 by 31.9%** over the CUDA L4 baseline on 200 reserved ArguAna and SCIDOCS queries using Granite R2, technical BM25, centroid feedback and residual reranking. Paired 95% gain CI [+0.0634, +0.1314]. [Confirmation](../evaluation/reports/phase7/confirmation.json)
2. **Raised pooled nDCG@10 from .4426 to .5228** on 1,271 previously disclosed queries across SciFact, NFCorpus and FiQA, improving every domain and winning 519 paired comparisons. [Historical comparison](../evaluation/reports/phase7/historical.json)
3. **Built a single-encoder CUDA retrieval profile** that delivered .3964 nDCG@10 at 42.9 ms warm p95 versus .3052 at 98.8 ms for fast L4 on 200 matched serial searches. [Latency and quality](../evaluation/reports/phase7/confirmation.json)
4. **Increased candidate Recall@20 from .5533 to .6438** and final Recall@10 from .4545 to .5505 across full corpora of 8,674 and 25,657 documents using an optional hybrid profile. [Summary](../evaluation/reports/phase7/confirmation.json) · [ArguAna](../evaluation/reports/phase7/G-arguana-maximum.json) · [SCIDOCS](../evaluation/reports/phase7/G-scidocs-maximum.json)
5. **Designed a preregistered evaluation covering 1,000 serial searches** across five distinct profiles, with zero recorded failures, paired bootstrap intervals and a 199-query deduplication sensitivity analysis. [Frozen plan](../evaluation/reports/phase7/freeze.json) · [Per-arm results](../evaluation/reports/phase7/confirmation.json) · [Sensitivity](../evaluation/reports/phase7/ablation.json)
6. **Diagnosed candidate-generation losses on 1,271 queries**, measuring 98.89% ANN overlap at 15 and a .5970 oracle nDCG@10 ceiling for the original candidate pool to prioritize retriever changes. [Diagnosis](../evaluation/reports/phase7/diagnosis.json)
7. **Trained 49,152-parameter retrieval adapters and fine-tuned 1.92M cross-encoder parameters**, then rejected a development-leading combination when its SciFact calibration loss exceeded .02. [Adapter](../evaluation/reports/phase7/train-hard.json) · [RankNet](../evaluation/reports/phase7/train-ranknet.json) · [Calibration](../evaluation/reports/phase7/calibration.json)

## Fifteen earlier technical achievements

1. **Served four isolated 10k-passage workspaces at 6 offered requests/s** for 65 seconds while ingesting in a fifth workspace and running a separate local decoder. Scoped lexical eviction improved goodput **2.85 → 6.01/s** and completions **188 → 390 of 390**. A separate burst still rejected **24/32**. [Baseline](../evaluation/reports/phase5b/load-default.json) · [Scoped](../evaluation/reports/phase5b/load-scoped.json)
2. **Validated optional CUDA reranking on 1,271 held-out queries.** Pooled nDCG@10 improved **.4156 → .4426**, paired 95% CI **[.0195, .0345]** for the gain. Candidate recall stayed .5012. [Ranking](../evaluation/reports/phase4c/retrieval.json)
3. **Benchmarked the original, CPU and CUDA paths on identical SciFact requests.** Warm p95 was **3,016 / 459 / 64 ms**, with **32 attempts per profile**. The broader 48-query quality comparison measured nDCG@10 **.4962 / .4285 / .5011**. [Timing](../evaluation/reports/phase4c/performance-comparison.json) · [Quality](../evaluation/reports/phase4c/retrieval.json)
4. **Trained and calibrated a MiniLM span reader on 11,936 examples.** Unsupported sentence outputs fell **206 → 105 / 600** on a reserved public-annotation cohort with supplied paragraphs. Answerable coverage rose **68.7% → 71.0%**. [Training](../evaluation/reports/phase5b/training.json) · [Answerability](../evaluation/reports/phase5b/answerability.json)
5. **Verified 10 real-model container checks** with CPU inference, including page-level citations, workspace isolation, data restoration and deletion. Docker served **24/24** serial uncached searches at **8.73 ms p95** on a two-page synthetic PDF. [Container](../evaluation/reports/phase5b/real-model.json)
6. **Measured 29.88 vs 3.77 successful requests/s** for CUDA and CPU at four clients on a 10k-passage fixture, with all **32/32 requests** per arm successful. Uncached p95 **1,232 → 137 ms**. [CPU](../evaluation/reports/phase4c/http-cpu-10000.json) · [CUDA](../evaluation/reports/phase4c/http-cuda-10000.json)
7. **Built a 57,638-passage FiQA hybrid index** in **75.36 seconds** after vector preparation. Exact text identity enabled reuse of **5,334 vectors**. [Indexing](../evaluation/reports/phase4c/index-fiqa.json)
8. **Verified FP16 ranking parity across three development slices** with **48 SciFact, 48 NFCorpus and 64 finance** queries. SciFact p95 **270.59 → 56.28 ms** from DirectML to CUDA L4. [GPU parity](../evaluation/reports/phase4y/gpu.json)
9. **Diagnosed 314/1,271 queries with no positive CPU candidate.** On FiQA, dense retrieval found positives on **234** queries missed by BM25; BM25 found positives on **33** queries missed by dense search. [Domain breakdown](../evaluation/reports/phase4c/retrieval.json)
10. **Verified exact-cache p95 of 14.2 ms on CPU and 17.5 ms on CUDA** from **32 confirmed hits per arm** at four clients and 10k passages. [CPU](../evaluation/reports/phase4c/http-cpu-10000.json) · [CUDA](../evaluation/reports/phase4c/http-cuda-10000.json)
11. **Compared raw local generation and verification with extraction fallback on 80 public annotated cases.** Citation recall rose **.405 → .506** and false answers on negatives fell **23/24 → 18/24**, with answerable coverage **96.4% → 76.8%**. [QA](../evaluation/reports/phase4c/qa.json)
12. **Caught two quality regressions in a controlled challenger.** MRR@10 fell **1.00 → .50** and verification **1.00 → 0**, triggering both fixture gates. [Release gate](../evaluation/reports/phase5a/regression-gate.json)
13. **Verified 6/6 operational controls and 5/5 recovery cases** in a synthetic suite covering queue limits, workspace denial, deletion during a read, a corrupt PDF, embedded document instructions and initialization failure. Semantic checks passed **10/12**. [Challenge](../evaluation/reports/phase5b/challenge.json)
14. **Stress-tested a 100,000-vector FAISS HNSW prototype** at **0.179 ms** ANN p95. Exact top-ten overlap fell to **71.6%**, supporting retention of the existing production index. [Scaling](../evaluation/reports/phase4y/hnsw100000.json)
15. **Audited 112 runtime pins and traced nine distinct open CVEs.** Scoped the private API to embedded storage and verified regressions to retain isolation while upstream fixes remained unavailable. [Audit](../evaluation/reports/phase6/security-review.json) · [Storage tests](../tests/test_phase5b_storage.py)

## Five strongest recruiter-facing achievements

Ranked for practical impact and strength of evidence.

1. Sustained **390/390** successful paced requests across four 10k-passage workspaces after isolating lexical invalidation by generation. [Load](../evaluation/reports/phase5b/load-scoped.json)
2. Improved held-out nDCG@10 **.4156 → .4426** with optional CUDA over **1,271** public questions. [Quality](../evaluation/reports/phase4c/retrieval.json)
3. Measured **3,016 → 64 ms** warm p95 on matched original-versus-CUDA SciFact requests. [Timing](../evaluation/reports/phase4c/performance-comparison.json)
4. Cut unsupported outputs **206 → 105 / 600** with an experimental calibrated answerability reader on supplied paragraphs. [Answerability](../evaluation/reports/phase5b/answerability.json)
5. Verified **10** real-model private container lifecycle checks, including restart and restored-volume citation parity. [Container](../evaluation/reports/phase5b/real-model.json)

## AI engineer

- Evaluated hybrid PDF retrieval over **1,271** held-out queries and raised pooled nDCG@10 **.4156 → .4426** through optional CUDA reranking. [Ranking](../evaluation/reports/phase4c/retrieval.json)
- Built an evidence acceptance challenger that cut unsupported outputs **206 → 105** on **600** reserved passage-scoped QA examples. [Answerability](../evaluation/reports/phase5b/answerability.json)
- Compared Qwen generation and verified fallback on **80** labeled QA cases, improving citation recall **.405 → .506** while measuring coverage loss. [Generation](../evaluation/reports/phase4c/qa.json)

## ML engineer

- Trained a local MiniLM reading head on **11,936** retained examples and calibrated abstention on a separate article split, yielding **.769 AUROC** on 600 reserved questions. [Training](../evaluation/reports/phase5b/training.json) · [Evaluation](../evaluation/reports/phase5b/answerability.json)
- Validated L4 FP16 reranking across **160** development queries in three slices. SciFact p95 dropped **270.59 → 56.28 ms** with unchanged aggregate nDCG@10. [Parity](../evaluation/reports/phase4y/gpu.json)
- Diagnosed **314/1,271** ranking queries with no positive candidate and quantified complementary dense and sparse retrieval failures. [Diagnosis](../evaluation/reports/phase4c/retrieval.json)

## Backend or AI infrastructure engineer

- Raised goodput **2.85 → 6.01 requests/s** by bounding lexical residency and scoping invalidation across four 10k-passage workspaces. Paced 429s fell **202 → 0**. [Before](../evaluation/reports/phase5b/load-default.json) · [After](../evaluation/reports/phase5b/load-scoped.json)
- Verified **10** real-model Docker lifecycle checks under CPU and memory limits, including cited answer parity after restart and backup restore. [Container](../evaluation/reports/phase5b/real-model.json)
- Tested **6/6** operational containment controls and **5/5** recovery paths with synthetic faults, including cross-workspace access, saturated queues and concurrent deletion. [Challenge](../evaluation/reports/phase5b/challenge.json)
