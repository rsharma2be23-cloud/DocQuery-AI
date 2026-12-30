# DocQuery-AI independent evaluation

[Benchmark dashboard](phase4c-dashboard.html) · [Reproduction and handoff](PHASE_4C_HANDOFF.md) · [Protocol frozen before labels](PHASE_4C_PROTOCOL.md) · [Machine-readable evidence](../evaluation/reports/phase4c/)

On 1,271 held-out queries, the optional CUDA profile raised pooled nDCG@10 from .4156 to .4426 and left candidate coverage unchanged. The original-matched 48-query slice exposed a quality cost for the production CPU profile. In the serial SciFact timing subset, warm p95 was 3,016 ms for the original, 459 ms for CPU and 64 ms for CUDA. Raw local generation produced just 20 correct short answers in 80 trials and made zero valid abstentions. The evidence supports the measured retrieval trade-off and continued private operation. Expenditure was ₹0.

## Held-out retrieval

The CPU and CUDA runs covered 1,271 queries with positive judgments over the complete SciFact, NFCorpus and FiQA corpora. The internal API returned up to 20 results for scoring. The separate HTTP benchmark uses the API response depth. Relevance is grade greater than zero for precision, recall, AP and reciprocal rank. nDCG uses linear graded gain. Precision divides by requested depth and AP by all judged positives. MAP@20 and MRR@10 are means of query-level scores. Unjudged documents are treated as nonrelevant. The full runs and 48-query original comparison had zero degraded retrievals.

|Domain|Profile|Queries|Recall@1|Recall@5|Recall@10|Recall@20|P@5|MRR@10|nDCG@10|MAP@20|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|SciFact|CPU|300|.4922|.7055|.8272|.8557|.1553|.6056|.6566|.6015|
|SciFact|CUDA|300|.5568|.7491|.8262|.8557|.1667|.6662|.6995|.6562|
|NFCorpus|CPU|323|.0495|.1228|.1508|.1925|.3146|.5268|.3246|.1312|
|NFCorpus|CUDA|323|.0584|.1259|.1567|.1925|.3238|.5595|.3407|.1388|
|FiQA|CPU|648|.1606|.3486|.4291|.4910|.1515|.4205|.3493|.2783|
|FiQA|CUDA|648|.1825|.3754|.4451|.4910|.1660|.4502|.3745|.3032|
|Query-weighted|CPU|1,271|.2106|.3755|.4524|.5012|.1939|.4912|.4156|.3172|
|Query-weighted|CUDA|1,271|.2393|.4002|.4618|.5012|.2063|.5290|.4426|.3447|

Domain-macro nDCG@10 was .4435 for CPU and .4716 for CUDA. The query-weighted difference was +.0270, paired 95% CI [.0195, .0345], paired dz .202, with 369 wins, 719 ties and 183 losses. Bootstrap intervals use 2,000 query resamples with seed 43. They are descriptive, with no correction for correlated topics, repeated source material or multiple comparisons. The strict leakage sensitivity slice scored CPU → CUDA .6559 → .6946 on SciFact, .3231 → .3397 on NFCorpus and .3493 → .3745 on FiQA. The JSON includes all requested depths, per-query scores and strict-slice counts. [Retrieval measurements](../evaluation/reports/phase4c/retrieval.json)

|Domain|RRF alone, CPU candidate order nDCG@10|CPU → CUDA delta nDCG@10 with 95% CI|Actual candidate recall, both arms|No positive in CPU candidates|Positive candidate, none in CPU top 5|
|---|---:|---|---:|---:|---:|
|SciFact|.6560|+.0429 [.0239, .0622]|.8557|41/300|42/300|
|NFCorpus|.3154|+.0161 [.0093, .0230]|.1925|80/323|31/323|
|FiQA|.3258|+.0252 [.0148, .0358]|.4910|193/648|89/648|

The GPU nDCG gain comes from reranking the existing candidate budget. Recall at 20 was identical to candidate recall in the two runs. The branch diagnostics distinguish candidate absence from early-ranking loss. On FiQA, dense found a positive when lexical missed on 234 queries. Lexical found a positive when dense missed on 33. NFCorpus averaged 38.19 positives per query, so depth 20 imposes a substantial recall ceiling independent of relevance scoring. Mean positive counts were 1.13 on SciFact and 2.63 on FiQA. Per-domain differences also reflect annotation density.

![Graded retrieval quality across all three domains](phase4c-retrieval.svg)

### Matched original pipeline

The first 16 hashed IDs per domain form the common 48-query slice. The original B1 uses the preserved code and L6 FP32 model under the compatible legacy FastEmbed wrapper. Both current arms use the same held-out query IDs and complete corpus texts. Legacy vectors were reused after checking equivalence to the original encoder at absolute tolerance 2e-6. The legacy BM25 and HNSW stores and retrieval calls ran as a separate process. This comparison measures complete retrieval profiles, with different ANN and reranker implementations.

|nDCG@10 on matched questions|Original B1|Production CPU|Optional CUDA|
|---|---:|---:|---:|
|SciFact, 16|.6808|.5572|.6957|
|NFCorpus, 16|.3823|.3642|.3929|
|FiQA, 16|.4256|.3641|.4147|
|Matched mean, 48|.4962|.4285|.5011|

The production CPU quality loss relative to B1 was −.0677, 95% CI [−.1171, −.0262]. CUDA's +.0048 delta relative to B1 had CI [−.0239, +.0363]. The latter supports a similar observed mean under the tested workload, with uncertainty in both directions. It does not establish equivalence. Mean candidate recall matched across the three profiles within each of the three 16-query slices. Historical results in the Phase 1 report used eight SciFact train queries on a smaller index and are excluded from these matched deltas. [Per-query and paired results](../evaluation/reports/phase4c/retrieval.json) · [Phase 1 results](../BASELINE_REPORT.md)

## Serving, indexing and original baseline

### Serial retrieval with the original pipeline

The same 16 held-out SciFact questions ran twice against the complete 5,183-document corpus. All 32 calls succeeded in each arm. A first call ran separately. Model and generation preparation differ by stack. Setup and first-call times together describe the cold harness path. Timing excludes rebuilding the index, decoding answers and HTTP.

|Profile|Warm p50 / p95 / p99|Warm requests/s|Setup / first call|Process peak|
|---|---:|---:|---:|---:|
|Original B1|2,756 / 3,016 / 3,080 ms|.37|4.08 / 10.43 s|1.07 GB|
|Production CPU|356 / 459 / 479 ms|2.80|2.49 / 1.23 s|.69 GB|
|Optional CUDA|51 / 64 / 65 ms|19.29|10.03 / .91 s|1.46 GB|

CPU reduced p95 against B1 by 84.8% (−2,557 ms, paired CI [−2,665, −2,423]). CUDA reduced it by 97.9% (−2,952 ms, CI [−3,022, −2,825]). CI resamples query positions with both repetitions retained. The profiles use different rerankers. On these same questions, nDCG@10 was .6808, .5572 and .6957 respectively. The original service predates the authenticated FastAPI route. Its comparison ends at the retrieval boundary. [Original serial](../evaluation/reports/phase4c/serial-b1.json) · [CPU serial](../evaluation/reports/phase4c/serial-cpu.json) · [CUDA serial](../evaluation/reports/phase4c/serial-cuda.json) · [Paired timing](../evaluation/reports/phase4c/performance-comparison.json)

![Accuracy and latency on the matched SciFact slice](phase4c-tradeoff.svg)

### Authenticated HTTP

The 10,000-passage loopback generation packs real public development passages into synthetic volumes. Both profiles received the same 16 held-out NFCorpus questions repeated twice at each concurrency. Four workers, four waiting slots and the normal 15-second deadline applied throughout. These are service capacity probes with a mixed corpus fixture. Use the official complete-corpus runs above for retrieval quality. Returned evidence was validated against the fixture generation and evidence path. CPU and CUDA ranked passages differently, and none of the matched successful HTTP response digests were identical in this sample.

|Profile|Clients|Successful p50 / p95 / p99 in ms|All-attempt p95 in ms|Successful / attempted per s|Succeeded / 32|HTTP 429|
|---|---:|---:|---:|---:|---:|---:|
|CPU|1|279 / 392 / 408|392|3.54 / 3.54|32|0|
|CUDA|1|56 / 64 / 68|64|18.21 / 18.21|32|0|
|CPU|2|506 / 653 / 670|653|3.75 / 3.75|32|0|
|CUDA|2|67 / 77 / 84|77|29.09 / 29.09|32|0|
|CPU|4|1,035 / 1,232 / 1,266|1,232|3.77 / 3.77|32|0|
|CUDA|4|129 / 137 / 152|137|29.88 / 29.88|32|0|
|CPU|8|2,107 / 2,393 / 2,427|2,393|3.77 / 3.77|32|0|
|CUDA|8|272 / 281 / 296|281|28.72 / 28.72|32|0|
|CPU|16|1,157 / 1,878 / 1,907|1,728|4.16 / 16.66|8|24|
|CUDA|16|239 / 312 / 320|284|24.96 / 88.76|9|23|
|CPU exact hit|4|11 / 14 / 21|14|327.12 / 327.12|32|0|
|CUDA exact hit|4|12 / 17 / 22|17|308.03 / 308.03|32|0|

Successful throughput divides HTTP 200 responses by the entire measured interval. Attempted throughput includes rejected requests. The apparently lower all-attempt p95 at 16 clients reflects quick rejections. There were no other HTTP errors. The 16-client p99 estimates are based on only eight and nine successes. CPU's first request took 1.58 s. CUDA used 7.01 s of setup before its 1.50 s first request. At four clients, process peak working set was 836 MB CPU and 1.61 GB CUDA. Peak Torch CUDA allocation was 265 MB and reserved allocator memory peaked at 403 MB during the GPU process. These values exclude driver-level aggregate VRAM use. At eight clients, mean queue time was 874 ms CPU and 112 ms CUDA. All hit measurements verified 32 retrieval-cache hits per profile. [CPU telemetry](../evaluation/reports/phase4c/http-cpu-10000.json) · [CUDA telemetry](../evaluation/reports/phase4c/http-cuda-10000.json)

### Full finance index build

The 57,638-document FiQA index reused 5,334 cached embeddings after exact text comparison and an encoder parity check. Encoding the other 52,304 vectors and preparing the blocks consumed about 3,002 summed seconds across parallel shards. The sum is not elapsed wall time. With vectors prepared, the combined Chroma and BM25S build took 75.36 s, or 765 passages/s, including 67.89 s for Chroma. It occupied 642.32 MB and the builder process peaked at 1.52 GB. These are corpus-index timings without PDF parsing, layout extraction or API publication. The initial legacy scratch timer accidentally reused a loop variable for the start time. Legacy build timings were discarded and the runner was corrected. The isolated legacy request timings and current corpus build are unaffected. [FiQA construction measurement](../evaluation/reports/phase4c/index-fiqa.json)

## Genuine local RAG

The production CPU retriever selected evidence for 80 public annotations. Qwen2.5-1.5B-Instruct Q4_K_M generated constrained short answers with evidence IDs on the local CPU. The SQuAD 2.0 cohort has 24 answerable and 24 unanswerable cases, scoped to each labeled paragraph. HotpotQA adds 16 distractor questions with multi-article evidence. FinQA adds 16 official test questions from financial text and structured rows. One article, paragraph window, text segment or table row is an evidence unit. The generator receives the first two ranked units, capped at 720 characters each. The oracle uses up to two annotated units and is subject to the same text cap. Gold references and support are held outside the retrieved prompt.

|Workflow|Exact / 80|Token F1|Answerable coverage|Incorrect among answers|Citation precision / recall|Abstention P / R / F1|E2E p95|
|---|---:|---:|---:|---:|---:|---:|---:|
|Raw retrieved generation|20|.337|96.4%|74.0%|.444 / .405|— / 0 / 0|6.40 s|
|Oracle-context generation|19|.378|98.2%|75.6%|.517 / .380|— / 0 / 0|5.24 s|
|Deterministic extraction|9|.171|57.1%|100%|.596 / .354|.273 / .375 / .316|.218 s|
|Verification + extraction fallback|23|.357|76.8%|72.1%|.463 / .506|.316 / .250 / .279|6.40 s|

Latency for oracle generation excludes retrieval. Other rows include the measured retrieval stage where applicable. This run overlapped corpus preparation, so use these timings to describe the evaluation conditions. Raw retrieved median first token was 2.25 s, with 22,735 total input tokens and 1,713 output tokens across 80 cases. The deterministic baseline returns relevant verbatim sentences. Exact match therefore measures fit to a short-answer interface, and token F1 reflects partial matching. Of 56 answerable cases, the raw model matched 20 exactly and fallback matched 17. Fallback's three additional exact matches overall came from six correct abstentions. Its paired change was +3.75 percentage points, 95% CI [−3.75, +11.25], paired dz .112. [QA outcomes](../evaluation/reports/phase4c/qa.json)

### Where answers failed

* **Unsupported answers and false acceptance.** Raw generation answered 23/24 labeled negatives. The remaining negative had malformed JSON. Retrieved generation had three schema failures and oracle generation had two, all included as errors in the denominators. Both generated arms made zero valid abstentions. Fallback answered 18/24 negatives. Raw support agreement was 6.5% and fallback 8.2% among emitted answers. The unsupported proxy counts an answer as supported only if its text matches the annotation, all required units are cited, every cited unit matches and the answer text appears in a cited excerpt. This penalizes paraphrases and valid arithmetic, while a verbatim phrase and a source ID cannot establish entailment. Human-reviewed claim-level faithfulness and unsupported-claim rate remain unmeasured.
* **Missing multi-document support.** Only 1/16 Hotpot questions had all annotated articles in the two passages shown to the decoder, versus 7/16 in the first five retrieved passages. Raw exact match was 3/16 and oracle-context exact match was 5/16. Oracle excerpts can still truncate relevant sentences. Two articles as a fixed context budget are a study limitation.
* **Numerical and unit errors.** Zero of 16 FinQA answers matched the signed, percent-aware numeric references within the fixed tolerance. The text-normalized metric initially treated a negative percent as matching an unsigned non-percent answer, because the shared word normalizer strips signs and percentage symbols. The final FinQA exactness uses signed numeric comparison and retains the generic text score for transparency. Another answer listed two operands whose sum was the expected result, without supplying that sum. Strict comparison accepts numeric references supplied by the dataset, with no inferred currency or percent conversion.
* **Source assignment.** Citation completeness among answered positives was 42.6% raw and 67.4% with fallback. Citation precision and recall compare evidence units with the supplied support groups. They are separate from answer correctness. For SQuAD, either overlapping window containing the answer satisfies the same evidence group. Raw exactness on SQuAD was 17/48, rising to 21/48 with fallback. Independent review would be needed to credit semantically correct paraphrases or assess source justification beyond annotation matching.

## Reproducibility and leakage

Phase 4Y system selection closed at `59a2d29`. Phase 4C committed its profile, cohorts, sampling and limits at `8ad44eb` before opening the reserved judgments. All test inputs remained private and unchanged. There was no fine-tuning, confidence calibration or search-setting selection on final results. The audit stores archive hashes, corpus and cohort fingerprints, prior queries and duplicates as counts and IDs. It does not publish raw judgments, passages or decoder outputs. [Protocol](PHASE_4C_PROTOCOL.md) · [Retrieval manifest](../evaluation/reports/phase4c/manifest.json) · [QA manifest](../evaluation/reports/phase4c/qa-manifest.json)

* Official BEIR test results include every positive-judged query. Excluding exact identifiers, exact normalized matches, Jaccard ≥.90 overlaps with available same-domain prior queries and repeated normalized test questions leaves 286 SciFact, 318 NFCorpus and 648 FiQA queries. Within-test normalized repeats were zero. Exact document-text duplicates after the first occurrence were 0, 40 and 39. Two NFCorpus test questions matched local Phase 4Y experimental training queries by normalized text. Neither experimental encoder was used in any final profile. The two IDs are recorded and excluded by the strict sensitivity analysis.
* SQuAD checked exact normalized overlap with the official training questions. Hotpot excludes the locally inspected dev24 by ID and question. FinQA excludes exact dev question, item and report matches. Project training question checks yielded zero exact overlap with these 80 QA examples. No full Hotpot or FinQA pretraining corpus is known. Public benchmark text may have appeared in upstream model pretraining. Metadata, numeric normalization and exact/near overlap heuristics do not eliminate all possible source or paraphrase leakage. [Leakage audit](../evaluation/reports/phase4c/leakage.json)
* The **1,000-question project benchmark objective remains incomplete**. The tracked process produced nine synthetic project validation items, with zero project questions approved by a human reviewer. That is 0/1,000 for the reviewed objective, plus 9/1,000 for prototype coverage. The 80 external QA judgments and 1,271 external retrieval judgments are useful validation, counted separately. Their authors and source datasets supplied the labels. No new human annotations were fabricated.

## Security and deployment boundary

The OSV PyPI scan checked 111 runtime pins and returned advisory identifiers for ChromaDB 1.5.9, orjson 3.13.0 and Pillow 13.0.0. Identifiers may alias the same underlying advisory. The scan covers the production API lock and does not certify inference overlays or native parsers. Keep the service private, authenticated and limited to trusted uploads. [OSV result](../evaluation/reports/phase4c/security-osv.json) · [Existing operational boundary](PHASE_4B_HANDOFF.md)

Local regression passed 185 tests with two existing upstream deprecation warnings. Ruff E9/F63/F7/F82 passed. An independent ir_measures fixture matched the new implementation's graded nDCG, precision, reciprocal rank and AP. Tests covered authentication, workspace access, input and queue bounds, cancelled jobs, evidence isolation, citations and generation retirement. The CI workflow runs selected offline tests and verifies container health, startup and persistence across restart. The handoff records verified pushes and workflow results. [Local verification](../evaluation/reports/phase4c/verification.json)

## Separate future work

Carry the rare lexical-only positives and NFCorpus's large judged positive sets into a new development study of candidate depth and fusion. Expand the evidence budget for multi-hop questions and rank coverage explicitly before decoding. Test typed numerical tools and a distinct abstention protocol with malformed-output detection. Use fresh development cohorts for those changes. Arrange blinded human review with source evidence and build the project's reviewed gold release before making faithfulness or broad production-readiness claims. Retest larger queues separately before making sustained concurrency claims.

## Résumé bullet candidates, ranked

1. Evaluated **2,542 full-corpus retrieval requests** across 1,271 independent test queries and two profiles. CUDA L4 raised pooled nDCG@10 **.4156 → .4426**, with paired 95% CI **[.0195, .0345]** for the absolute gain. [Retrieval](../evaluation/reports/phase4c/retrieval.json)
2. Measured opt-in CUDA at **29.88 successful requests/s** versus **3.77** for CPU with four concurrent clients over 10,000 passages. All 32 requests per arm succeeded, and p95 fell from **1,232 ms to 137 ms**. [CPU](../evaluation/reports/phase4c/http-cpu-10000.json) · [CUDA](../evaluation/reports/phase4c/http-cuda-10000.json)
3. Compared the original, CPU and CUDA systems on identical held-out SciFact requests. CUDA reduced warm p95 **3,016 ms → 64 ms**, while the broader 48-query legacy comparison measured nDCG@10 of **.4962 original, .4285 CPU and .5011 CUDA**. [Timing comparison](../evaluation/reports/phase4c/performance-comparison.json) · [Matched accuracy](../evaluation/reports/phase4c/retrieval.json)
4. Assembled **57,638** FiQA passages into a **642 MB** Chroma and BM25S generation in **75.36 s** after vector preparation. Verified exact text identity for all **5,334** reused cached embeddings. [Index build](../evaluation/reports/phase4c/index-fiqa.json)
5. Decomposed ranking failures across three domains and identified **314/1,271** queries with zero positives in the CPU candidate pool. FiQA's dense branch found a relevant document on **234** queries missed by the lexical branch. [Candidate diagnostics](../evaluation/reports/phase4c/retrieval.json)
6. Benchmarked local generation, extraction and fallback on **80 independent QA cases**. Verification plus fallback raised citation recall **.405 → .506** and reduced false answers on known negatives **23/24 → 18/24**, with answerable coverage falling from **96.4% to 76.8%**. [Annotated QA](../evaluation/reports/phase4c/qa.json)
7. Audited test separation for **1,271 retrieval queries** and identified **19** IDs for a stricter sensitivity analysis, including **two** exact matches to project research training questions. The trained alternatives were absent from the evaluated profiles. [Test manifest](../evaluation/reports/phase4c/manifest.json) · [Leakage audit](../evaluation/reports/phase4c/leakage.json)
8. Reported queue saturation at **16 clients**, with **24/32 CPU** and **23/32 CUDA** HTTP 429 responses, and verified **32/32 exact hits** at four clients with **14 ms CPU** and **17 ms CUDA** p95. [CPU load](../evaluation/reports/phase4c/http-cpu-10000.json) · [CUDA load](../evaluation/reports/phase4c/http-cuda-10000.json)
9. Verified **185 local regression tests**, including workspace and citation protections, and audited **111 pinned dependencies**. Reported upstream advisories in three packages and retained the private deployment boundary. [Regression evidence](../evaluation/reports/phase4c/verification.json) · [OSV snapshot](../evaluation/reports/phase4c/security-osv.json)
