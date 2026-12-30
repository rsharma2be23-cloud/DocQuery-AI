# Phase 4X optimization results

**Decision** — Use shared generation readers and incremental publication. Keep equal RRF over MiniLM and BM25S, with a 20-pair ceiling. On the measured Windows machine use four threads for L2 INT8 by default. Choose L4 FP32 on DirectML when optimizing the longer retrieval workload. Both configurations run through the application. The private CPU image retains L2 and two threads. Keep extractive verification. No live deployment, hosted inference or paid services. Phase 4C remains closed.

[Research and protocol](PHASE_4X_RESEARCH.md) · [Commands, Git and CI](PHASE_4X_HANDOFF.md) · [Raw development reports](../evaluation/reports/phase4x/)

## Evidence for the choice

Uncached, warmed application retrieval over 5,183 SciFact and 3,633 NFCorpus documents. Each slice uses 48 queries in deterministic ID-hash order. SciFact validation was used for selection. NFCorpus development was previously observed. MiniLM top 15 plus BM25S top 15, equal RRF, top ten returned. Times cover the retrieval function, outside HTTP. Recall and nDCG use binary judgments. MiB is process high-water RSS including libraries and earlier stages, excluding dedicated GPU memory.

|Slice and application profile|R@5|R@10|MRR@10|nDCG@10|p50 / p95 / p99 ms|QPS|MiB|
|---|---:|---:|---:|---:|---|---:|---:|
|Science L2 INT8, 2 threads|.6597|.7431|.4664|.5318|515 / 713 / 728|1.88|706|
|Science L2 INT8, 4 threads|.6597|.7431|.4664|.5318|356 / 460 / 480|2.71|706|
|Science L2 DirectML|.6597|.7431|.4539|.5215|140 / 173 / 201|7.04|648|
|Science L4 DirectML|.6701|.7431|.5716|.6053|239 / 281 / 304|4.14|655|
|Science L6 DirectML|.6701|.7431|.5560|.5997|338 / 407 / 415|2.96|699|
|Nutrition L2 INT8, 2 threads|.0987|.1304|.5337|.3285|490 / 630 / 649|2.07|792|
|Nutrition L2 INT8, 4 threads|.0987|.1304|.5337|.3285|350 / 438 / 452|2.92|795|
|Nutrition L2 DirectML|.1009|.1314|.5337|.3323|133 / 160 / 221|7.59|734|
|Nutrition L4 DirectML|.1013|.1319|.5370|.3367|227 / 274 / 309|4.50|743|
|Nutrition L6 DirectML|.0976|.1322|.5226|.3365|327 / 411 / 427|3.13|786|

L4 met 300 ms p95 on both observed slices. Neither reached 150 ms. Relative nDCG changes were +13.8% and +2.5%. [Paired query bootstrap](../evaluation/reports/phase4x/frontiers.json), 5,000 resamples, seed 43, gives descriptive 95% intervals for absolute changes of [.025, .126] and [−.012, .028]. The first slice was used for selection. Neither interval adjusts for model selection or related queries. Four nutrition top tens changed IDs between CPU runs with different first-stage pools, with no per-query metric changes. All science CPU top tens matched.

Use the clean two-thread repeat as the reference. The initial serial run partly overlapped finance vector preparation and measured 928 / 622 ms p95. Both runs are retained. Model order was fixed, machine load varied and individual p99 estimates on small samples are noisy.

### Fresh finance confirmation

[FiQA dev](../evaluation/reports/phase4x/rank-fiqa.json) used the fixed 64 of 500 queries, all 1,238 development positive documents plus 4,096 hash-selected distractors. No normalized query or document matches against the previous corpora, five duplicate texts within this pool. Document IDs and judgments stayed intact. No exhaustive near-duplicate or pretraining audit was possible. Exact MiniLM lookup replaces ANN for this reduced-corpus comparison. The 8,193,024-byte matrix took 219.8 s to encode. Cache checkpoints were private.

|Fixed comparison or diagnostic|R@5|R@10|MRR@10|nDCG@10|
|---|---:|---:|---:|---:|
|L2 INT8|.4467|.5560|.5682|.4813|
|[L4 DirectML](../evaluation/reports/phase4x/gpu-fiqa.json)|.4901|.5682|.5884|.4968|
|Ettin 32M, capped at 256|.5281|.6013|.6164|.5234|
|Candidate cascade|.4483|.5899|.5704|.4978|
|RRF alone|.5010|.6419|.5240|.4795|
|65% dense convex score fusion|.5475|.6318|.6704|.5694|

L4 gained 3.2% relative nDCG, with 16 wins, 12 losses and 36 ties. Absolute 95% interval [−.016, .047]. Its Recall@10 interval also spans zero. This is limited evidence of transfer. FiQA L4 **scoring alone** measured 326 ms p95. The 300 ms target did not generalize. L2 branch plus scoring p95 was 393 ms. Confirmation scoring overlapped reduced-corpus experiments. The convex arm was already fixed and trailed RRF on science validation. Selecting it using finance results would consume the confirmation. Ettin had possible FiQA training exposure and lost nutrition recall.

## Diagnosis

[Science CPU spans](../evaluation/reports/phase4x/clean2-validation.json) compared with [GPU spans](../evaluation/reports/phase4x/gpu4-validation.json). Stage times below are p50 / p95 / p99 in ms. Shares sum per-query stage time divided by total wall time. Nested and parallel stages overlap.

|Stage|L2 CPU|CPU share|L4 GPU|GPU share|
|---|---|---:|---|---:|
|Dense including query encoder|7.84 / 12.10 / 14.97|1.5%|7.26 / 12.18 / 13.03|3.0%|
|BM25S|1.57 / 1.89 / 2.05|.3%|1.46 / 2.08 / 2.51|.6%|
|Fusion|.59 / .98 / 1.05|.1%|.55 / .84 / .99|.2%|
|Pair tokenization|13.76 / 24.80 / 28.62|2.8%|14.12 / 20.16 / 21.57|5.9%|
|Pair inference|491 / 674 / 696|95.0%|214 / 251 / 278|88.6%|
|Rerank total|505 / 702 / 718|98.1%|229 / 271 / 294|96.4%|

The [historical outlier](../evaluation/reports/phase4x/outlier.json) remains in the primary 182-query held analysis. Query 175 recorded 31,215,640 ms. Primary p50 / p95 / p99 were 909 / 1,206 / 1,521 ms at .0058 QPS. Omitting only that duration gives 907 / 1,197 / 1,290 ms at 1.0655 QPS. All judgments remain unchanged. Five new two-thread repeats took 343–359 ms with successful retrieval. [Original timestamps](PHASE_3A.md) agree with the long wall interval. No original process CPU trace survives to distinguish sleep from another stall.

## Service and publication

Real Uvicorn on loopback, HTTPX connection reuse, one authenticated workspace, three generated PDFs, 24 requests per level and four API workers. Zero errors or degraded responses among completed runs. All answer checks used extraction. Never extrapolate these short passages to the science corpus.

|Concurrent clients|Serial QPS / p95 ms|Shared readers and clients, two threads|Final CPU QPS / p95 ms|Final CPU queue / lock mean ms|L4 GPU QPS / p95 ms|
|---:|---|---|---|---|---|
|1|22.1 / 50|48.2 / 25|58.1 / 19|.08 / .020|26.7 / 49|
|2|22.6 / 94|69.7 / 33|82.1 / 28|.14 / .022|33.1 / 79|
|4|22.2 / 187|63.3 / 75|88.4 / 51|.43 / .025|34.8 / 121|
|8|22.0 / 388|75.6 / 116|89.3 / 97|26.55 / .025|33.7 / 244|

[Baseline](../evaluation/reports/phase4x/http-serial.json) · [Shared](../evaluation/reports/phase4x/http-shared.json) · [Final CPU](../evaluation/reports/phase4x/http-final.json) · [GPU](../evaluation/reports/phase4x/http-gpu.json). Four-client workspace wait fell from 121.27 to .025 ms. At eight clients queue time fell from 136 to 27 ms. CPU peak stayed near 695 MiB. GPU peak reached 848 MiB. Nine final CPU answers measured p95 of 4.08 ms for query embedding, 1.60 ms for vector lookup, .30 ms for loading snapshot JSON, .36 ms for verification and 19.67 ms overall.

Per-workspace writer preference prevents new readers from delaying a waiting publication. Native branch and correction futures retain the generation through completion, including after cancellation or a request deadline. A bounded private Chroma client pool evicts idle clients only. Publication drains readers before swapping the pointer. Retirement closes clients and evicts caches. The executor and branch submissions stay bounded. Parsing remains serialized. No authorization or rate-limit relaxation.

Rebuilds reuse aligned, named, content-addressed records and matching vector digests inside the live workspace only. Lexical statistics and destination collections are rebuilt. The thirteen-document unchanged run fell from 359 to 287 ms and deletion from 399 to 314 ms. Adding ten documents rose from 488 to 529 ms. Savings depend on the unchanged fraction.

The [paired publication check](../evaluation/reports/phase4x/publication.json) reused exactly the same eight generated PDF byte streams. Mean unchanged build time across three repeats was 295.1 ms full and 193.2 ms incremental (34.5% lower). All eight vectors were reused. Retrieval returned the complete expected ID set after addition, repeated rebuild and deletion. Chunk text and every metadata field except the parse timestamp matched. Holding a reader kept the old pointer and directory alive. After release the old directory disappeared and a scoped lookup for the deleted ID returned 404.

This check exposed a five-result cap even when the API requested ten. The fix forwards retrieval depth for both scoped and ordinary requests. Answer generation retains its five-document context. A mock also needed to accept the depth argument. In the incremental check the metadata allowlist and JSON reserialization microprobes had p95 below .002 and .010 ms respectively. Six requests peaked at 271,312 traced Python bytes excluding native allocations. The microprobes do not measure the entire HTTP serializer.

## Model and training ablations

The [CPU pilot](../evaluation/reports/phase4x/cpu.json) used twelve validation queries, twenty saved pairs per query, length sorting and dynamic batch padding. These are warm scoring times. Initialization includes imports. Peaks accumulate within each process. Limits are in tokens. [Matched 256](../evaluation/reports/phase4x/matched.json) · [Torch](../evaluation/reports/phase4x/pytorch.json) · [DirectML](../evaluation/reports/phase4x/gpu.json).

|Model and backend|Limit|R@5 / R@10|MRR / nDCG@10|Pairs/s|p95 ms|Init ms|Peak MiB|
|---|---:|---|---|---:|---:|---:|---:|
|L2 PyTorch|512|.583 / .750|.413 / .493|22.2|1,025|6,475|779|
|L2 ORT FP32|512|.583 / .750|.413 / .493|28.2|892|210|818|
|L2 OpenVINO FP32|512|.583 / .750|.413 / .493|41.8|656|1,163|818|
|L2 DirectML FP32|512|.583 / .750|.413 / .493|120.9|235|2,049|463|
|L2 ORT INT8|512|.583 / .750|.463 / .530|38.6|699|127|517|
|L4 ORT INT8|512|.667 / .750|.567 / .609|18.5|1,366|187|818|
|L6 ORT INT8|512|.583 / .750|.467 / .534|12.6|2,063|182|1,056|
|L2 ORT INT8|256|.583 / .667|.470 / .519|73.1|307|111|319|
|Ettin 17M INT8|256|.583 / .667|.510 / .548|67.2|322|268|1,099|
|Ettin 32M INT8|256|.667 / .833|.590 / .646|20.2|1,075|333|398|
|Mixedbread xsmall INT8|256|.583 / .750|.483 / .547|10.0|2,110|860|1,099|
|ColBERT small INT8 MaxSim|299 + marker|.667 / .750|.536 / .588|14.8|1,493|263|1,099|

* [Order audit](../evaluation/reports/phase4x/agreement.json) found twelve exact FP32 orders for Torch, OpenVINO and DirectML against ORT FP32. INT8 changed three winners and averaged 97.5% top-ten overlap. The [128-token four-thread trial](../evaluation/reports/phase4x/short.json) reached 93 ms p95 but only .583 R@10. Reject truncation as a default.
* [Kernel pilot](../evaluation/reports/phase4x/kernels.json) calibrated static QDQ on 48 fit pairs. Static gave 767 ms p95 and .464 nDCG versus 514 ms and .530 for dynamic. Full optimization yielded eight DynamicQuantizeMatMul nodes and basic optimization zero, with 652 ms basic p95. Six threads and spinning reached 418 and 430 ms. Neither was established under concurrent load. Batch eight changed order. Keep batch four, no spinning, session reuse and one inter-op thread.
* ColBERT used about 1.81 MB per query in temporary document vectors. Its candidate-only latency argued against a new full token index on this host. No PLAID, WARP or XTR service was deployed.
* Ettin 32M produced .6524 nDCG and .7639 R@10 on the larger validation slice. On nutrition its R@5 fell from .0987 to .0572 and R@10 fell from .1304 to .1297. It failed the cross-domain gate.

### Selection and pruning

[Validation](../evaluation/reports/phase4x/rank-validation.json) · [Observed nutrition](../evaluation/reports/phase4x/rank-external.json) · [Finance](../evaluation/reports/phase4x/rank-fiqa.json). Reuse the Phase 3 fit-only hard negatives. L4 INT8 at 256 tokens scored 561 candidates in 117 mixed-label groups in 14.54 s. CPU linear students trained on 20 fixed interaction features in .43 s, with 1,112 pair comparisons available. No embedding fine-tuning. The comparison LambdaMART model came from Phase 3.

|nDCG@10|Science|Nutrition|Finance|
|---|---:|---:|---:|
|RRF / weighted RRF|.5842 / .5745|.3143 / .3223|.4795 / .5254|
|Min-max convex / robust median and IQR|.5678 / .5779|.3239 / .3097|.5694 / .4761|
|Query-dependent rank fusion|.5528|.3223|.4850|
|LambdaMART / supervised logistic|.5614 / .5892|.2873 / .3253|.4285 / .4845|
|Pointwise / pairwise teacher|.5513 / .5652|.3105 / .3152|.5061 / .5328|
|Margin regression / listwise|.5706 / .5665|.3214 / .3157|.5195 / .5000|
|Candidate cascade|.5233|.3365|.4978|

Dense distance is negated for score combination. Missing branches contribute zero. The students saw mined, science-only candidates. Mean lexical score shifted −.94 training standard deviations on nutrition and mean fusion score shifted −.81 on finance. Bias from mining and unjudged positives remains plausible. No domain-balanced supervised training or conformal guarantee is claimed.

The cascade combines normalized point, margin and listwise scores with RRF, preserves the leading five and both branches’ top three, and widens from 12 to 16 near a score tie. Every query still uses the expensive ranker. The bypass counter below is the counterfactual of skipping it entirely. Loss means any decrease in R@5, R@10 or nDCG@10.

|Slice|Pairs full → cascade|Candidate recall → retained|Gold pruned / previously top ten|Tail gold rescued vs same-size prefix|Cascade losses / RRF-only losses|
|---|---|---|---|---:|---|
|Science, 48|20 → 15.48|.785 → .753|2 / 2|2|3 / 9|
|Nutrition, 48|18.75 → 15.04|.162 → .148|19 / 8|15|5 / 18|
|Finance, 64|20 → 15.53|.679 → .670|3 / 0|2|6 / 22|

Nutrition was already missing most relevant documents at candidate generation. Reject pruning despite the savings. Ranker comparisons use the same stored pools within each slice. Fusion controls can reorder the full branch union. These are separate candidate strategies.

## Retrieval alternatives

* Full-corpus [science](../evaluation/reports/phase4x/lexical-scifact.json) and [nutrition](../evaluation/reports/phase4x/lexical-nfcorpus.json) lexical tests used all 186 validation and 323 development queries with exact dense lookup. All 30 empty nutrition BM25S results lacked in-vocabulary tokens. Technical tokenization recovered four. Character n-grams recovered all 30, raising hybrid nDCG from .3086 to .3177 on nutrition but lowering science from .6105 to .5993. BM25+ reached .6399 / .3078. BM25L, title weighting and parameter changes gave no reliable cross-domain win. Variants also change IDF handling.
* Reduced pilots used all sampled positives plus 256 distractors. [Science](../evaluation/reports/phase4x/sparsefp-validation.json) had 24 queries and 279 documents. [Nutrition](../evaluation/reports/phase4x/sparsefp-external.json) had six queries and 421 documents. FP32 SPLADE used 128 tokens, 64 document and 32 query terms. CSC arrays occupied 265 / 338 KB, encoding reached 6.35 / 6.20 documents per second, query p95 was 55 / 22 ms and process peak stayed below 940 MiB. The separate INT8 export gave empty vectors on four simple probes and .014 / .000 nDCG. Treat that export as failed. These artifacts came from different repositories, so the cause is unresolved.

|Reduced pilot nDCG@10|Science|Nutrition|
|---|---:|---:|
|BM25S / dense|.700 / .863|.260 / .498|
|SPLADE FP32|.818|.469|
|Dense + BM25S|.835|.458|
|Dense + SPLADE|.854|.574|
|All three|.821|.545|
|GTE small / late pooling|.947 / .948|.547 / .540|

* [Science segmentation](../evaluation/reports/phase4x/neural-validation.json) and [nutrition](../evaluation/reports/phase4x/neural-external.json) measure document relevance, without span-level annotations. GTE encoded 5.3 / 7.4 documents per second versus MiniLM 20.8 / 15.9. Pooling 96-token spans after encoding increased science vectors from 279 to 1,090. The 512-token encoder truncated 28 science and 49 nutrition documents. This is a bounded late-pooling pilot. MiniLM title-conditioned sentence chunks gave .901 science nDCG versus .887 for sentence or hierarchical chunks and .888 for token or section boundaries. Source spans were checked. [Synthetic probes](../evaluation/reports/phase4x/synthetic-embeddings.json) gave both models 6/6 paraphrases, MiniLM 6/6 technical contrasts and GTE 5/6. Retain the production encoder pending full-corpus evidence.
* [Vector sweep](../evaluation/reports/phase4x/indexes.json) used all 5,183 science vectors. Exact FAISS Flat and NumPy measured .409 and .477 ms p95. Memory mapping took .563 ms. Scalar INT8 used 1.99 MB versus 7.96 MB FP32, retaining .977 exact-neighbor recall. Rescoring 100 restored 1.000 on this sample but needed both representations. FP16 storage retained .9995. Binary signs gave .552, rising to .941 after rescoring. HNSW16 gave .894 at .042 ms. IVF64 Flat gave .864, IVF-PQ .460 at .332 MB. No switch from versioned Chroma based on a single-size search microbenchmark.
* [HotpotQA development](../evaluation/reports/phase4x/bridges.json) used the previously observed 24 queries and pooled articles. Complete supporting titles at five rose from 13 to 19 with the prior title graph and 18 with query-conditioned links. Anchored reformulation fell to 11. At ten, counts were 22, 23, 23 and 22. This arm uses exact dense and technical lexical fusion, outside deployed reranking. Complete title coverage alone cannot establish answer correctness.

## Generation and confidence

[Qwen 0.5B Q4_K_M](../evaluation/reports/phase4x/qwen.json) ran on llama.cpp CPU, four threads, greedy decoding, 64 output tokens maximum, 1,024-token context, prompt reuse off. Server startup was 1.32 s, peak 560 MiB. Same 24 annotated synthetic cases and strict Phase 3D rubric. Under this rubric an unsupported output can include a valid paraphrase outside the accepted spans. Earlier [FLAN](../evaluation/reports/phase3/grounded-generation.json) scored 6/24 full and 3/24 compressed.

|Actual decoding|Correct|Answered|Unsupported|Valid / emitted citations|Abstention F1|Input tokens|Median TTFT ms|Median tokens/s|p95 total ms|
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
|Full|4|24|20|0 / 1|0|2,997|460|65.3|699|
|Repeated sentences removed|4|24|20|0 / 0|0|2,744|438|63.8|935|
|Deduplicated plus JSON|13|17|8|1 / 3|.471|3,272|673|52.8|1,253|

Only one structured answer had complete citations. The [guarded replay](../evaluation/reports/phase4x/reliability.json) used the original source sentences and achieved 22/24 with 19/19 supported citations, .889 abstention F1 and 16/24 coverage. Every accepted JSON case was replaced by extraction. Credit those results to the fallback. Keep generated output out of the default path.

On the separate missing-support proxy, a logistic stack over model mean, disagreement and feature extremity increased nutrition coverage from .257 to .493, while false acceptance rose from .164 to .334 and ECE from .058 to .131. False rejection fell from .597 to .257. Reject automatic confidence promotion. This proxy measures evidence sufficiency and cannot estimate live hallucination rates.

## Pareto decisions and boundaries

[Screen and selection](../evaluation/reports/phase4x/selection.json) · [Frontiers](../evaluation/reports/phase4x/frontiers.json). A finite staged screen compared validation quality, p95, p99, QPS and process memory. L2 DirectML and L4 DirectML were non-dominated in the live science runs. L4 was fastest among configurations passing both quality guardrails. L2 DirectML had the lowest measured latency and RSS, but missed the science nDCG gate. Ettin 32M led the scoring-only science screen. The CPU service at eight clients led concurrent throughput. The smallest vector representation gave poor neighbor fidelity. All three raw generator arms traded latency, tokens and answer quality. Separate frontiers avoid combining measurements from incompatible workloads.

Large-scale multi-vector indexing, cross-request dynamic batching, broad expansion, GPU-only deployment, Matryoshka retraining, long-context model replacement, parallel native PDF parsing, live hosted generation and trained compression were outside the validated configuration. No public service was started. [Handoff](PHASE_4X_HANDOFF.md) records the remaining limitations and exact recovery procedure.
