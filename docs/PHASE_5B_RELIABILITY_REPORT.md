# Phase 5B · Answer reliability and release review

**Decision — continue private evaluation.** The optional multi-workspace profile completed a short 6/s window without a rejection. A subsequent burst lost 24 of 32 attempts. The default extractor still falsely accepted 166 of 300 public negatives. Nine dependency CVEs remain open. No application was publicly deployed, and the phase cost ₹0.

[Operating handoff](PHASE_5B_HANDOFF.md) · [Risk register](PHASE_5B_SECURITY.md) · [Raw evidence](../evaluation/reports/phase5b/) · [Checkpoint](PHASE_5B_CHECKPOINT.md)

## Why citations were insufficient

The [5A pilot](../evaluation/reports/phase5a/public-safety.json) produced nine answers on sixteen unanswerable SQuAD 2.0 training examples. A verified quote proves that text occurs in a document. The question can still contain a false premise. Reviewing each failure against its supplied paragraph identified these gaps. Prefixes refer to public question IDs.

|ID|What a correct system must distinguish|
|---|---|
|5ad4c5|Populations studied versus homeland being located|
|5a5ce7|Size of archives versus size of the CEO email subset|
|5a103c|East bank versus requested west bank|
|5ad259|A curriculum that was shaped versus one explicitly excluded|
|5ad120|Left-wing versus right-wing organizations|
|5a2c82|A claim about Croatian versus one about Dalmatian|
|5a8450|Disappearance from a range in 1890 versus a count in 1941|
|5a1382|Concealing building elements versus accentuating them|
|5a4eb4|Northern US and Canadian plains versus South America|

The default preview now rejects certain explicit directional and negative-premise mismatches after claim verification. It retains existing identity, instruction, unit, number, contradiction and authorization checks. An insufficient extract cannot populate structured quantities. The rules are asymmetric and can miss paraphrases, scope and competing facts. Hosted generation has a different verification path.

## Independent passage study

The [split manifest](../evaluation/reports/phase5b/split.json) pins public **training** data. Thirty articles touched by the pilot were excluded. Stable title hashing, normalized question deduplication, disjoint paragraph hashes and balanced sampling yielded 12,000 training, 1,000 calibration and 600 reserved test examples. The test covers 84 articles. No final Phase 4C judgments were opened or used to select policies. This is an independent internal split of public annotations. Topic correlation, possible pretraining overlap and public labeling errors remain. No new human judgments were collected.

The [challenger](../evaluation/phase5b/span.py) initializes a new span head over cached MS MARCO MiniLM L4. Impossible examples target the null token. Training retained 11,936 examples after dropping truncated or unmappable positive spans. Two epochs of AdamW at 4e-5, batch 16, 256 tokens and mixed precision took 82.4 seconds on the RTX 3050. Mean batch loss fell 2.246 → 1.544. Peak Torch allocation was 627 MB. [Training](../evaluation/reports/phase5b/training.json)

We scored the best contiguous context span up to 24 tokens against the null span. Logistic calibration used the margin on the calibration articles. We maximized balanced accuracy there subject to at least 55% answerable coverage, fixing the null cutoff at .44 before evaluation. A non-null prediction must map to a verified sentence. The reader returns that sentence, sometimes the first occurrence of a repeated span. Retrieval confidence, dense/sparse agreement and corrective search require ranked candidates. A supplied paragraph has no meaningful branch margin or second source. Existing [confidence and correction work](PHASE_4Y_OPTIMIZATION_REPORT.md) remains separate. We did not add an external NLI dependency or treat relevance as entailment. [Calibration](../evaluation/reports/phase5b/calibration.json)

### Matched results

Each arm saw the same 300 positives and 300 negatives. The [evaluator and per-example outcomes](../evaluation/reports/phase5b/answerability.json) compare the old preview with only the new premise check disabled, today's preview, and an experimental GPU reader. All timings are warm passage processing including local checks. Retrieval and decoding are excluded.

|Metric|Prior preview|Default guard|Experimental reader|
|---|---:|---:|---:|
|False accepts / 300|181|166|95|
|False acceptance rate|60.3%|55.3%|31.7%|
|False rejection rate|31.3%|31.7%|29.0%|
|Answerable coverage|68.7%|68.3%|71.0%|
|Abstention precision / recall|.559 / .397|.585 / .447|.702 / .683|
|Abstention F1|.464|.507|.693|
|Unsupported proxy / 600|206|191|105|
|Unsupported among answers|53.2%|51.5%|34.1%|
|Correct incl. abstentions|50.0%|52.3%|68.0%|
|Reference-bearing positives / 300|181|180|203|
|Verbatim cited outputs / answers|100%|100%|100%|
|Citation completeness proxy|60.3%|60.0%|67.7%|
|Null AUROC / average precision (AUPRC)|.542 / .523|.565 / .538|.769 / .760|
|Brier / 10-bin ECE|.458 / .458|.435 / .435|.198 / .055|
|Mean / p95 ms|1.20 / 3.04|1.15 / 2.84|5.88 / 8.32|

A correct positive contains an annotated normalized span in a returned sentence. An unsupported output is an accepted negative or a positive missing that span. Citation faithfulness here checks source text and citation formatting. Completeness counts positives with a cited reference match over all positives. A long sentence may match by accident. These proxies cannot certify semantic correctness. Preview probability metrics use binary decisions, while the reader supplies a continuous pre-verification null score. ECE uses equal-width bins.

The reader reduced unsupported outputs by **49.0%** relative to the old preview, missing the 50% target. Abstention F1 remained below .90. Paired test-question bootstrap intervals for unsupported rate change were −16.83 percentage points [−20.83, −12.67] for the reader and −2.50 [−3.83, −1.33] for the default guard (4,000 draws, seed 530). Intervals exclude retraining uncertainty and article clustering. Reader mean latency added 4.68 ms. Keep it experimental until multi-passage selection, domain transfer, contradiction handling and CPU cost are independently measured.

## Retrieval and load comparisons

|Profile and fixture|Successful / offered|429 / timeout|Successful/s|Successful p95 / p99 ms|
|---|---:|---:|---:|---:|
|[CPU default](../evaluation/reports/phase5a/load-cpu-1.json), 5A four workspaces 1/s|65/65|0 / 0|1.00|948 / 1,188|
|[CPU default](../evaluation/reports/phase5a/load-cpu.json), 5A four workspaces 2/s|124/130|6 / 0|1.88|4,216 / 4,552|
|[CUDA](../evaluation/reports/phase5a/load-cuda-2.json), 5A four workspaces 2/s|130/130|0 / 0|1.98|2,558 / 2,935|
|[CUDA baseline](../evaluation/reports/phase5b/load-default.json), 5B 6/s|188/390|202 / 0|2.85|4,755 / 5,311|
|[CUDA five slots](../evaluation/reports/phase5b/load-multi.json), 5B 6/s|373/390|17 / 0|5.75|332 / 2,704|
|[CUDA scoped eviction](../evaluation/reports/phase5b/load-scoped.json), 5B 6/s|390/390|0 / 0|6.01|108 / 117|

Each 5B arm used four authenticated 10k-passage workspaces, 16 recurring queries, four workers, four waiting slots, a 15 s deadline and 65 s of scheduled arrivals. Exact retrieval and pair caching were off. All 390 attempts per arm finished with no client omissions or transport errors. Goodput divides HTTP successes by elapsed wall time including drain. The final 64.94 s interval ends just after the last of 390 arrivals, explaining 6.01/s at 6 offered/s. All successful passage fingerprints agreed across arms. The 5A workload had no competing decoder.

Two lexical cache entries repeatedly evicted active tenants. Increasing residency to five with a 256 MiB serialized-file budget helped, but building and deleting in a fifth workspace still cleared all entries. Evicting only the affected generation reduced misses from 13 to 5 across the complete trial. The final cache retained four indexes charged at 222 MB. File size is a proxy, Python heap overhead and transient loads are additional. Five-second sampled API RSS maxima were 2.20, 2.04 and 1.94 GB. Mean executor waits fell from 1,166 to 45.8 to .11 ms. One run per arm in fixed order gives no long-duration memory or fairness guarantee.

|Other simultaneous or subsequent activity|Baseline|Five slots|Scoped|
|---|---:|---:|---:|
|Single upload, build, answer and delete, seconds|19.00|6.29|1.25|
|Local generated answer + source correct|12/12|12/12|12/12|
|Generation p95 / p99 ms|1,934 / 2,139|1,514 / 1,701|1,337 / 1,353|
|Separate 16-client burst successes / 32|9|9|8|
|Burst 429 / timeout|23 / 0|23 / 0|24 / 0|
|Burst successful p95 / p99 ms|3,869 / 3,970|412 / 422|385 / 393|
|First success after drain, ms|108|49|47|

The real Qwen 1.5B Q4 CPU side workload generated a number and E1 citation every five seconds from synthetic supplied facts. All 36 completed at about .20 correct/s per arm, without a timeout, malformed response or rejection. This is process contention with a separate single-slot decoder. The API itself used deterministic extraction for the mixed update. No paid generation occurred.

Retain the default CPU profile and opt into multi-workspace residency only on a measured host. Saturation after the steady window still calls for backpressure. Existing length-sorted GPU batches serialize model execution. The 4Y queue experiment traded fewer rejections for higher tail latency. Extra batching delay, adaptive admission, per-tenant queues and CPU spillover were deferred because the dominant repeatable cost was avoidable index churn. CPU spillover would compete with decoding and could change rankings. Fixed workspace rate limits do not guarantee fairness. No new scheduler or burst capacity claim is made.

### Historical single-client HTTP comparison

|10k fixture, 32 successes per cell|Uncached p95|Confirmed hit p95|Pooled held-out nDCG@10, separate 1,271 queries|
|---|---:|---:|---:|
|[CPU](../evaluation/reports/phase4c/http-cpu-10000.json)|391.6 ms|14.2 ms|.4156|
|[Optional CUDA](../evaluation/reports/phase4c/http-cuda-10000.json)|64.1 ms|17.5 ms|.4426|

[Phase 4C ranking evidence](../evaluation/reports/phase4c/retrieval.json) is historical. Ranking models and retrieval parameters remain unchanged. Matched payload checks on the new workload cover only its queries.

## Docker and operational robustness

The [CI job](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52809251245/job/163466431263) verified ten checks on a two-page generated PDF, including a page-2 citation, denial in a second workspace, persistent answer parity after restart, stopped-volume copy to a fresh volume and deletion. The [receipt](../evaluation/reports/phase5b/real-model.json) records one document embedding and 25 query embedding, lexical, fusion and pair-compute events per arm. The 264.66 MB non-root image used externally mounted MiniLM L6 and the upstream L2 AVX2 INT8 export. It ran with a read-only root, 2 CPUs and 2 GiB. The 5A fixture-model test remains separate.

|Same Linux runner, 24 serial uncached requests each|Native|Docker|
|---|---:|---:|
|Launch to health / first readiness ms|1,015 / 305|1,393 / 309|
|Index job with polling ms|257|257|
|Retrieval p50 / p95 / p99 ms|8.37 / 14.82 / 18.44|8.20 / 8.73 / 11.54|
|Successful/s, zero rejected|103.7|123.0|
|Peak memory metric|445 MB process RSS|326 MB cgroup peak|

Readiness includes database checks and model initialization. Docker returned to health in 1.61 s after restart. Launching the restored volume through a verified answer took 1.88 s after copying. Native ran first. Shared page cache, CPU limits, short sample and non-equivalent memory accounting preclude an intrinsic container speed or memory benefit claim. Docker verified real neural retrieval and reranking with extractive answers. GPU and generative model containers remain unverified.

The [synthetic challenge](../evaluation/reports/phase5b/challenge.json) passed **10/12** semantic cases, including decimal sum, mean, mixed units, missing inputs, adversarial instructions and conflicting numbers. An ambiguous pilot question returned two teams and a founder question accepted a visitor. Neither is a supported single answer. Operational controls contained **6/6** cases, including a hostile sentence actually embedded in a PDF. Raw retrieved text remains untrusted. All five cases with a recovery step recovered. After the simulated initialization fault, readiness took 118 ms. A valid upload and build after corrupt input took 7.95 s. Authorized recovery after a denied lookup took 15.6 ms, recovery after queue saturation 13.4 ms, and deletion completion plus stale-evidence checks after releasing the read lease 310 ms. Single observations include job polling. [Additional recovery probes](../evaluation/reports/phase5b/recovery.json) all passed. These are engineering fixtures, with no population-level attack success estimate.

## Ranked résumé candidates

1. Doubled successful retrieval throughput from **2.85 to 6.01 requests/s** under a 65-second CUDA workload across four 10k-passage workspaces, cutting paced 429s from **202 to 0**. Separate bursts still rejected 24/32. [Before](../evaluation/reports/phase5b/load-default.json) · [After](../evaluation/reports/phase5b/load-scoped.json)
2. Trained and calibrated an experimental MiniLM span reader on **11,936** retained examples. On 600 reserved questions, reduced unsupported sentence outputs **206 → 105** and raised positive coverage **68.7% → 71.0%**. [Training](../evaluation/reports/phase5b/training.json) · [Evaluation](../evaluation/reports/phase5b/answerability.json)
3. Validated **10** model-backed CPU container checks including workspace isolation, page citations and volume restoration. Measured **8.73 ms** p95 on 24 uncached searches of a two-page fixture. [Docker](../evaluation/reports/phase5b/real-model.json)
4. Isolated index invalidation across tenants, reducing a concurrent upload-to-delete cycle from **6.29 s to 1.25 s** while preserving ranked payloads and **12/12** separate generation controls. [Intermediate](../evaluation/reports/phase5b/load-multi.json) · [Scoped](../evaluation/reports/phase5b/load-scoped.json)
5. Improved default extractive abstention F1 **.464 → .507** across 600 balanced public questions while retaining **68.3%** answerable coverage. [Matched outcomes](../evaluation/reports/phase5b/answerability.json)
6. Built a synthetic RAG challenge suite with **6/6** operational controls contained, **5/5** measured recoveries and two identified semantic failures across 12 questions. [Challenge](../evaluation/reports/phase5b/challenge.json)
7. Audited **112** API package pins, reconciled advisory aliases to **nine** open CVEs and restricted private storage to embedded providers. [Audit](../evaluation/reports/phase5b/audit.json) · [Controls](PHASE_5B_SECURITY.md)
