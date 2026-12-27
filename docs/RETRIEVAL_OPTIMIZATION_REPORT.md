# Phase 2 retrieval optimization

The experiments ran locally on Windows with Python 3.12.4 and the CPU-only dependency freeze. The Phase 1 hardware record identifies an AMD Ryzen 7 5800HS with 16 logical processors and approximately 15.4 GiB RAM. No hosted inference was used. All retrieval judgments in this report come from development workloads. SciFact uses its train split. The frozen final test judgments and the Phase 1 baseline artifacts were preserved.

The original B1 hybrid and corrected B2 hybrid measured 2,650.82 and 2,699.60 ms warm p95, respectively. Both reached .8924 nDCG@5 and 1.0 Recall@5 on the eight-query, 128-abstract light fixture. Corrected B2 throughput was .410 requests/s and peak process working set was about 1,033 MiB. Reranking accounted for 99.4% of its mean latency. The pure-dense B0 ran at 12.96 ms p95 and .9375 nDCG@5. See [paired baseline methods and uncertainty](../BASELINE_REPORT.md).

## Final application comparison

The final run used the original light workload, seed 412, 128 abstracts, eight questions and 16 measured requests after warm-up. It included retrieval, context formatting and citations, with the exact cache disabled. The `ranker_option` in the new artifact identifies the executed ONNX L2 INT8 backend. The historical `reranker` field retains the configured PyTorch fallback model name.

| Metric | Phase 1 corrected B2 | Phase 2 application | Change |
|---|---:|---:|---:|
| End-to-end p95, excluding generation | 2,699.64 ms | 782.27 ms | −71.0% |
| End-to-end p50, excluding generation | 2,469.71 ms | 621.22 ms | −74.8% |
| Throughput | .410 requests/s | 1.602 requests/s | 3.91× |
| Peak process working set | 1,033 MiB | 652 MiB | −36.9% |
| Recall@5 | 1.0000 | 1.0000 | 0 |
| nDCG@5 | .8924 | .9352 | +.0428 |
| Dense index build throughput | 12.94 abstracts/s | 20.60 abstracts/s | +59.2% |
| Combined index size | 3.21 MB | 3.57 MB | +11.3% |

Both variants returned all 16 measured requests without a reported error. The eight historical questions are a small performance regression workload. The paired aggregates measure one Windows machine with a shared operating system. Read the larger ablation and independent confirmation results before drawing quality conclusions for another corpus. [Raw application timing and manifest](../evaluation/reports/phase2/application-light.json)

## Profile, lexical search and branch dispatch

| Probe | Before | After | Observed effect |
|---|---:|---:|---|
| Dense lookup p95, 24 paired lookups | 13.58 ms | 8.72 ms | 35.8% lower with reused Chroma handles |
| Splitter p95, 32 records | 3.07 ms | 2.95 ms | Small improvement with tokenizer and splitter reuse |
| Lexical p95, 5,183 abstracts | 30.39 ms | 0.776 ms | 97.4% lower with identical top-10 order |
| Lexical throughput, 5,183 abstracts | 49.19 requests/s | 1,439.75 requests/s | Warm requests |
| Dense plus lexical p95 | 10.57 ms | 10.14 ms | Bounded threads won over serial and the 10.89 ms asyncio bridge on 48 requests per mode |

Partial lexical selection measured 28.69 ms p95 at 5,183 abstracts. Numba reached .682 ms p95 with a longer cold start. BM25S remains the default. Its index used approximately 29.1 MB, built in 1.04 s and first served the probe in 267 ms. Recall@10 was .7917 and nDCG@10 was .6419 across equivalent scorers at that size. [Raw CPU profiles and all lexical and branch alternatives](../evaluation/reports/phase2)

## Local cross-encoder

| Reranker | p95 | Pair throughput | Peak working set | Recall@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| L6 PyTorch | 2,529.50 ms | 8.20/s | 726 MiB | 1.000 | .8924 |
| L2 ONNX INT8 | 460.91 ms | 52.10/s | 382 MiB | 1.000 | .9352 |

The optimized reranker reduced p95 by 81.8% and ran 6.36× as many pairs per second in this stage-only probe. Initialization took 226 ms versus 7,618 ms. The INT8 artifact was 51.5 MB versus 90.9 MB for the PyTorch weights. Top-five overlap with L6 was .775. The eight-query sample supports retaining configurable alternatives and the PyTorch fallback. L6 ONNX FP32, L6 INT8, OpenVINO, L4 INT8 and batch/thread trials remain in the [raw reports](../evaluation/reports/phase2).

## Tokenizer-aware chunks

MiniLM reserves two of its 256 input tokens for special tokens. The 81-setting sweep included recursive, fixed-token, sentence, section and hierarchical configurations. Recursive splitting lost 9,859 tokens across 98 of 180 chunks. Sentence splitting at 224 content tokens and 10% overlap eliminated measured truncation and recovered a synthetic tail fact while preserving .875 lexical Recall@5. Page-scoped parent expansion retains character offsets and has a context budget. Cross-page neighbors require evidence of benefit. Generation quality was outside this offline probe. [Chunking measurements](../evaluation/reports/phase2/chunks.json)

## Embedding model and CPU configuration

All original questions reached 1.0 Recall@5 and Recall@10. The same eight historical technical questions and their separately scored synthetic rewrites ran against 128 SciFact abstracts. Each model used its documented prompt scheme and a fresh local Chroma index. Timings cover 16 warm searches. Peak is process working set, including the application runtime.

| Model and batch/threads | Original nDCG@10 | Original MRR@10 | Rewrite nDCG@10 | p95 ms | Embeddings/s | Ingest s | Peak MiB | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniLM 8/1 | .9375 | .9167 | 1.0000 | 9.27 | 13.74 | 9.92 | 387 | 2.67 |
| MiniLM 4/2 | .9375 | .9167 | 1.0000 | 6.28 | 21.75 | 5.42 | 312 | 2.67 |
| MiniLM 16/2 | .9375 | .9167 | 1.0000 | 7.63 | 17.68 | 6.23 | 520 | 2.67 |
| BGE-small 8/1 | .9288 | .9063 | .8750 | 23.12 | 2.77 | 46.28 | 533 | 2.67 |
| E5-small 8/1 | .9539 | .9375 | 1.0000 | 31.08 | 2.33 | 55.30 | 664 | 2.67 |
| BGE-base 8/1 | 1.0000 | 1.0000 | .8750 | 70.04 | .90 | 140.91 | 978 | 2.95 |
| E5-base 8/1 | 1.0000 | 1.0000 | .9375 | 94.70 | .83 | 156.53 | 1,055 | 2.95 |

MiniLM 4/2 improved p95 by 32.2% and encoding throughput by 58.3% against MiniLM 8/1 with identical measured ranking metrics. It remains the application encoder. The larger models' better original rankings were paired with slower searches and weaker rewrite rankings on this deliberately small probe. [All seven model trials](../evaluation/reports/phase2)

## Contextual indexing

The paired probe indexed raw SciFact abstracts, with title as the controlled context treatment. The PDF path can additionally use document title metadata, outline headings, page, captions and page-scoped parent excerpts. Search returns the same original evidence in every mode. No new embedding truncation was detected, although 85 of the 128 raw abstracts were already longer than the model limit in this single-abstract workload.

| Index treatment | Recall@5 | nDCG@10 | Warm p95 ms | Build s |
|---|---:|---:|---:|---:|
| Plain hybrid | .875 | .9042 | 6.78 | 6.61 |
| Contextual dense | .875 | .8973 | 8.33 | 6.43 |
| Contextual BM25 | .875 | .9167 | 6.93 | 6.19 |
| Both branches contextual | .875 | .9144 | 6.98 | 6.61 |
| Plain hybrid with reranking | 1.000 | .9813 | 493.45 | 6.35 |
| Contextual hybrid with reranking | 1.000 | .9813 | 653.35 | 6.51 |

There were zero failures in all six variants. The reranked contextual variant had the same quality at higher measured p95 on this sample. Plain indexing stays the default. The narrow title-only treatment does not establish the effectiveness of each PDF metadata field. [Contextual trials and per-query scores](../evaluation/reports/phase2)

## HNSW

The 1,000-abstract, 30-query probe used exhaustive float32 scoring as an independent exact reference. Six search breadth values, six further construction combinations and two additional distances were compared to the default. The main probe reported depth 10. Defaults, cosine and inner product also tested depths 5 and 30. Times exclude query embedding, and process RSS includes the benchmark harness and embedding runtime.

| Chroma setting | ANN Recall@10 | Evidence Recall@5 | Evidence nDCG@10 | Search p95 ms | Insert vectors/s |
|---|---:|---:|---:|---:|---:|
| Default L2, ef_search 100 | 1.0000 | .8500 | .8049 | .798 | 6,285 |
| L2, ef_search 16 | .9567 | .8500 | .8056 | .729 | 6,421 |
| L2, ef_search 32 | .9833 | .8500 | .8056 | .808 | 6,476 |
| L2, ef_search 64 | 1.0000 | .8500 | .8049 | .800 | 6,460 |
| L2, ef_search 64, ef_construction 64 | 1.0000 | .8500 | .8049 | .772 | 5,964 |
| L2, ef_search 256 | 1.0000 | .8500 | .8049 | 1.173 | 5,484 |
| Cosine, ef_search 64 | 1.0000 | .8500 | .8049 | .783 | 6,440 |

Defaults retained exact agreement and throughput on this scale. The smaller breadth result shows why evidence relevance and ANN agreement need separate measurements. A few missed exact neighbors happened to leave evidence Recall@5 unchanged. FAISS was optional and the reference used equivalent exhaustive NumPy scoring. [ANN trials, index sizes, RSS and per-query results](../evaluation/reports/phase2)

## Incremental indexing and repeat queries

All update trials rebuilt BM25 and wrote a separate Chroma generation. The benchmark changed both text and identity for the selected rows, checked their removal from the new vector store and counted vectors reused from the previous generation. PDF parsing reuse was tested separately using two real in-memory PDFs. Figures are reparsed when the existing optional vision integration is enabled, so a partial provider result can recover.

| Requested update | Changed / 128 | Vectors reused | Full ms | Incremental ms | Speedup |
|---|---:|---:|---:|---:|---:|
| 1% | 1 | 127 | 6,105 | 333 | 18.35× |
| 5% | 6 | 122 | 6,285 | 543 | 11.57× |
| 10% | 13 | 115 | 6,052 | 913 | 6.63× |
| 25% | 32 | 96 | 6,136 | 1,690 | 3.63× |

The exact repeat-query probe measured 663.53 ms uncached and .193 ms warm p95, across 16 requests per mode with identical IDs. The cache served 17 hits following eight compulsory misses, including probe warm-up. Warm-cache throughput is memory lookup throughput for identical queries on one immutable generation. The pair-score cache handles repeated scoring at different result depths. Semantic reuse passed guard unit tests and stays opt-in pending a broader false-hit study. [Update and cache measurements](../evaluation/reports/phase2)

## Persistent optimization, ablations and independent confirmation

Optuna screened four configurations and completed 12 six-objective trials. The median pruner was enabled and all four screening trials completed. Five trials were on the Pareto frontier. The study used 16 SciFact train tuning queries and 13 separate development queries after excluding a held query that shared judged evidence with tuning. The same 1,000-abstract index served both subsets. Objectives maximized Recall@5, nDCG@10 and MRR@10 and minimized p95, sampled process RSS and context tokens across the top five. RSS is a coarse process-level measure with shared caches and allocations. [Study results](../evaluation/reports/phase2/optuna-8c455535bd2d-12.json) · [Pareto chart](../evaluation/reports/phase2/pareto-8c455535bd2d-12.svg)

| Held SciFact configuration | Recall@5 | nDCG@10 | MRR@10 | p95 ms | Requests/s | Mean context tokens |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2 application default | .9231 | .8124 | .7756 | 632.26 | 1.83 | 2,069 |
| Maximum tuning quality, trial 4 | .9231 | .8278 | .7949 | 206.39 | 6.08 | 1,689 |
| Lowest measured tuning RSS, trial 0 | .9231 | .8278 | .7949 | 202.89 | 6.36 | 1,679 |
| Balanced and low latency, trial 6 | .8462 | .7740 | .7500 | 16.52 | 69.37 | 1,686 |
| Dense only | .9231 | .8475 | .8231 | 13.89 | 90.82 | 1,642 |
| Lexical only | .7692 | .7408 | .7308 | 5.75 | 198.22 | 1,729 |
| Equal-weight RRF ablation | .8462 | .8014 | .7628 | 17.08 | 73.76 | 1,706 |
| Weighted RRF ablation | .9231 | .8037 | .7654 | 16.39 | 71.37 | 1,669 |
| Score fusion ablation | .9231 | .8475 | .8231 | 14.75 | 75.96 | 1,681 |
| Query-dependent fusion ablation | .8462 | .8024 | .7885 | 16.96 | 72.57 | 1,686 |
| MMR disabled ablation | .8462 | .7740 | .7500 | 9.44 | 121.89 | 1,661 |

The fusion and MMR ablations used the balanced configuration as the control. It already disabled reranking. The separately recorded no-rerank row repeats that configuration and captures timing variation. Trial 4 used 15 dense and 25 lexical candidates, normalized score fusion, a five-pair reranker cap and MMR disabled. On held SciFact, proportional Recall@5 was unchanged for all 13 queries. nDCG@10 improved on queries 304 and 27 by .131 and .069, respectively, and was unchanged for the other 11. The balanced candidate was faster but lost evidence on this split. [Paired per-query ablation data](../evaluation/reports/phase2/optuna-8c455535bd2d-12.json)

| Independent NFCorpus dev, 30 queries | Recall@5 | nDCG@10 | MRR@10 | p95 ms | Requests/s |
|---|---:|---:|---:|---:|---:|
| Phase 2 application default | .1591 | .4169 | .6579 | 443.53 | 2.62 |
| Trial 4 | .1404 | .3927 | .6714 | 164.08 | 8.28 |

NFCorpus used a separate 1,000-document development index. Trial 4 exceeded the one-percentage-point loss threshold on both Recall@5 and nDCG@10. The application therefore keeps 15 dense candidates, 15 BM25S candidates, equal RRF with damping 60, and up to 20 reranker candidates. The candidate profiles remain available as opt-in configurations. [Independent confirmation and per-query scores](../evaluation/reports/phase2/confirm-nfcorpus-96ad7b21ebcc.json)

On NFCorpus, five queries lost Recall@5, four improved and 21 were unchanged. Ten lost nDCG@10, 11 improved and nine were unchanged. The largest individual drops were .500 Recall@5 and .514 nDCG@10.

## Verification and limits

The full suite passed 117 tests. Chroma emitted one deprecation warning for the legacy embedding configuration in the HNSW round-trip test. The offline neural PDF smoke, Ruff syntax checks and Pareto SVG parse passed. The stored Optuna study was reopened at the same budget and recognized the completed artifacts. The source archives matched their Phase 1 SHA-256 values. The versioned fixture and baseline reports retained their existing contents. Paid inference spend was ₹0.

The largest dense optimization and confirmation indexes held 1,000 abstracts each. The lexical comparison reached 5,183 documents. Evidence judgments score document retrieval, and the project still lacks a human-reviewed PDF gold set. Generation quality, model-generated contextual descriptions and cross-page expansion were outside the executed offline evaluations. The optional semantic cache guard has unit coverage and awaits larger false-hit evaluation. All performance figures concern the tested workload and hardware. [Reproduction commands and GitHub verification ledger](PHASE_2_HANDOFF.md)
