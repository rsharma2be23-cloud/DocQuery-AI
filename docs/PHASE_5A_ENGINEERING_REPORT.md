# Phase 5A engineering report

[Monitoring and recovery handoff](PHASE_5A_HANDOFF.md) · [Checkpoint](PHASE_5A_CHECKPOINT.md) · [Machine-readable results](../evaluation/reports/phase5a/)

All measurements are local or GitHub runner simulations. Paid spend was ₹0. The deployed retrieval settings and final held-out data were preserved. The private deployment restriction remains in effect.

## Observability

The service now records bounded stage histograms, safe request IDs and structured response logs without application data. Workers and indexing jobs carry the originating context. The ring retains 192 events. Eight concurrent emitters recorded 480 events with consistent ID attribution and counters. A dedicated operator scope controls both telemetry endpoints. Stage histograms include parsing, OCR when enabled, embedding, both retrieval branches, fusion, scoring, evidence selection, generation, verification and job publication. Token counts depend on provider usage fields. Cache hits and failures use labeled counters. HTTP header timing and stream outcomes are distinct.

Six paired-order loopback trials ran with the same 1k index, queries and engine. Both modes completed 96 uncached requests without errors and returned matching response digests. Median per-trial p95 rounded to 347 ms in both modes. Individual p95 values ranged from 335 to 384 ms. At this sample size the instrumentation cost was below the observed run-to-run variation. The measurement disables recorder callbacks and response logging in the off arm, while retaining authorization, correlation and executor behavior. [Overhead evidence](../evaluation/reports/phase5a/observability.json)

Prometheus histograms fit the existing endpoint and the HTML dashboard requires no extra runtime. OpenTelemetry's context and span concepts informed correlation. The current exporter is a bounded single-process trace view. It has no OpenTelemetry collector or cross-host trace delivery. MLflow is for evaluating and archiving release candidates. [Prometheus](https://prometheus.io/docs/practices/histograms/) · [OpenTelemetry](https://opentelemetry.io/docs/concepts/signals/traces/) · [MLflow](https://mlflow.org/docs/latest/ml/tracking/)

## Evaluation gates and provenance

The deterministic gate runs stable branch fixtures through RRF and citation validation. The champion achieved MRR@10 1.00, Recall@5 1.00 and verification 1.00. Reversing the branch results in a test fixture lowered MRR@10 to .50 and verification to zero, which triggered both gates. Two runs were recorded in local SQLite MLflow. The release artifact fingerprints synthetic data, configuration, dependency lock, verifier source and available local ONNX binaries. The pinned CUDA model revision is recorded. The latency threshold demonstration uses synthetic numbers for stable CI. A neural promotion decision needs real paired local measurements. [Gate results](../evaluation/reports/phase5a/regression-gate.json)

## Reliability and recovery

A timeout signals the worker and prevents downstream cooperative work. Native calls can still hold their slot and snapshot lease until they return. Answer routes return 503 on incomplete retrieval, and the retrieval-only route may return flagged partial evidence. Hosted failures extend a bounded exponential cooldown. SDK retries remain disabled, and the rate-limit behavior uses simulated provider traffic.

|Local probe|Recovery or check time|
|---|---:|
|Reranker unavailable, then restored|13.20 ms|
|Lexical manifest invalid, then restored|12.78 ms|
|Rebuild failed, prior generation stayed available|331.41 ms|
|Stopped-state backup restored|84.92 ms|
|Delete after restore, including stale evidence check|334.21 ms|

All five operations passed on one synthetic PDF, with exact answer comparisons. The first two times begin after the dependency was restored. Job measurements include polling. The first fault probe encountered the workspace rate limit because its poll interval was too short. The corrected probe preserved the quota. These are controlled lifecycle checks, with no production recovery percentile or disaster-recovery guarantee. [Recovery artifact](../evaluation/reports/phase5a/recovery.json)

## Defensive security evaluation

Citation dereference now rejects conflicting records at one evidence ID. Declared sizes are checked before consuming upload bodies, with the streaming cap still enforced. Authorization stays scoped to the authenticated workspace. The fixed semantic integrity probe rejected 7/7 invalid evidence cases and accepted both legitimate controls. It emitted zero unauthorized results and separately rejected the ambiguous lookup. Existing regression tests exercise direct and indirect instructions, uploads, filename validation, numeric conflicts and workspace isolation. The synthetic cases test source binding, number changes and conflicts independently of instruction filtering. The artifact measures verification cost on those cases. It supplies no general attack-success rate or public adversarial benchmark. [Security evidence](../evaluation/reports/phase5a/security.json)

The public answerability check used 16 answerable and 16 unanswerable examples from SQuAD 2.0 training, with the labeled paragraph supplied as evidence. It returned an answer for 9/16 negatives, abstained on 7/16 positives and matched an annotated span in 7/16 positives. This exposes a coverage and abstention gap outside the synthetic integrity fixtures. It is a development sample of extraction behavior. [Public answerability results](../evaluation/reports/phase5a/public-safety.json)

OSV checked all 112 final runtime pins and reported outstanding advisories in ChromaDB, orjson and Pillow. The installed pins were the latest available PyPI versions at the check. Mitigations remain private authenticated access, trusted uploads, loopback binding and non-root container limits. No CVE closure or hostile-document isolation is implied. [Final OSV findings](../evaluation/reports/phase5a/osv-final.json) · [PyPI release check](../evaluation/reports/phase5a/pypi.json)

## Serving and provisional objectives

Paced loopback requests used a real 10,000-passage development index copied into each of four isolated workspaces, four workers and four waiting slots. A separate workspace attempted PDF upload, indexing, a checked answer and deletion during each window. Exact results caching was disabled. The 65-second steady trials use scheduled arrivals, followed by a separate 16-client, 32-attempt burst. The same workstation ran both engines. Goodput divides successes by full elapsed wall time. Every transport or HTTP failure remains in the artifacts.

|Profile and offered rate|Scheduled / accepted / succeeded|429 / timeout|Successful requests/s|Successful p50 / p95 / p99|Mean queue wait|
|---|---:|---:|---:|---:|---:|
|CPU 1/s|65 / 65 / 65|0 / 0|1.00|783 / 948 / 1,188 ms|.65 ms|
|CPU 2/s|130 / 124 / 124|6 / 0|1.88|3,004 / 4,216 / 4,552 ms|784 ms|
|CUDA 6/s|390 / 211 / 211|179 / 0|3.16|2,399 / 3,409 / 4,279 ms|1,089 ms|
|CUDA 2/s|130 / 130 / 130|0 / 0|1.98|1,978 / 2,558 / 2,935 ms|117 ms|

CPU completed the mixed document lifecycle in 14.93 s at 1/s and 42.12 s at 2/s. The CUDA 6/s mixed update returned an HTTP error. Bursts rejected 23/32 at CPU 1/s, 24/32 at CPU 2/s and 23/32 at CUDA 6/s. These rates are a saturation observation, separate from the steady windows. The next request succeeded after draining the burst in 0.55–0.75 s in these three runs. CPU 2/s RSS rose from 1.06 GB after warm-up to 1.48 GB near completion, with a sampled maximum of 1.51 GB. CUDA 6/s RSS rose from 1.90 to 2.16 GB, including loaded models and workspace indexes. CUDA reserved 239 MB at the end of that window. Short windows cannot separate sustained leak behavior from lazy index residency. [CPU 1/s](../evaluation/reports/phase5a/load-cpu-1.json) · [CPU 2/s](../evaluation/reports/phase5a/load-cpu.json) · [CUDA 6/s](../evaluation/reports/phase5a/load-cuda.json)

The first CPU pilot at 3/s ran into admission pressure on an update poll. A second pilot lost a Windows loopback connection. Both failures prompted harness corrections. Read-only job polling now backs off on 429 and transport failures count as failed attempts. The first CUDA pilot began before loading Torch and did not complete its cold request. The corrected CUDA trial reports model setup separately. At the 6/s pace, startup required 7.65 s of model setup plus a 1.47 s first response.

At a matched 2/s pace CUDA completed six more requests than CPU, and successful p95 fell 39.3% from 4,216 to 2,558 ms. CUDA completed the mixed lifecycle in 9.94 s and its burst still rejected 23/32 attempts. Peak observed process memory was above 2 GB for the CUDA workload, which was outside the model-free CPU container's 2 GiB test scope. [CUDA 2/s](../evaluation/reports/phase5a/load-cuda-2.json)

Use provisional envelopes of **1 offered request/s total on CPU** with p95 below 1.2 s, and **2/s on optional CUDA** with p95 below 3 s. Both targets use at least 99% successful, nondegraded responses under the measured four-workspace setup, excluding overload bursts from the steady SLI and reporting overload separately. Inspect offered load, 429s, timeouts, transport errors, queue wait and peak working set together. Revalidate over longer windows and with actual tenancy before treating these targets as service commitments.

## Container lifecycle

The first expanded CI smoke built and started the private image, then failed at indexing because the runtime lock omitted SciPy, an existing BM25S build dependency. Adding the locally validated SciPy 1.18.1 pin let the same smoke pass all seven checks. CI ran with a non-root user, read-only root filesystem, bounded tmpfs, dropped capabilities, 2 CPU limits and a 2 GiB memory cap.

The passing image measured 264.7 MB. Launch-to-health was 5.75 s and restart-to-health was 1.93 s on that runner. The test verified upload, indexing, retrieval, extractive answer, evidence lookup, exact answer payload after restart and deletion. It used fixture embeddings and scores with the real parser, Chroma, BM25S and verifier. Model-backed inference inside Docker remains unmeasured. [Container measurement](../evaluation/reports/phase5a/container.json) · [Passing workflow](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52802460972)

## Verification and résumé candidates

The complete local suite passed **195 tests** with two existing deprecation warnings. Ruff passed. GitHub verified the offline subset and the corrected container checks. [Verification receipt](../evaluation/reports/phase5a/verification.json) · [Handoff ledger](PHASE_5A_HANDOFF.md)

1. Built request-correlated RAG telemetry with a **192-event** cap, recording **480/480 stage events** in an eight-worker test. In paired loopback trials, both modes completed **96/96** requests with matching payloads and median trial p95 near **347 ms**. [Overhead](../evaluation/reports/phase5a/observability.json)
2. Established versioned deterministic release gates and local MLflow tracking. A controlled challenger halved MRR@10 from **1.00 to .50** and reduced citation verification from **100% to 0%**, triggering both quality gates. [Release evaluation](../evaluation/reports/phase5a/regression-gate-final.json)
3. Added cooperative cancellation and fail-closed answer handling for incomplete retrieval. Verified **5/5** fault and lifecycle probes, including model recovery in **13.2 ms** after restoration and exact payload parity after backup restore. [Recovery measurements](../evaluation/reports/phase5a/recovery.json)
4. Ran paced 10k-passage serving across four authenticated workspaces. At **2 requests/s**, CUDA served **130/130** attempts versus **124/130** CPU and cut successful p95 **4.22 s → 2.56 s**. [CPU](../evaluation/reports/phase5a/load-cpu.json) · [CUDA](../evaluation/reports/phase5a/load-cuda-2.json)
5. Caught and fixed a missing sparse-index runtime dependency by expanding Docker CI to **seven** lifecycle checks under a non-root, read-only setup. The verified **264.7 MB** image reached health in **5.75 s** and preserved the answer payload across restart using fixture models. [Container](../evaluation/reports/phase5a/container.json)
6. Rejected **7/7** invalid evidence cases and accepted **2/2** legitimate controls. Audited **112** runtime pins and documented unresolved advisory exposure in three packages. [Evidence checks](../evaluation/reports/phase5a/security.json) · [Dependency audit](../evaluation/reports/phase5a/osv-final.json)
7. Evaluated answerability controls on **32** independently annotated public training examples. The preview still answered **9/16** labeled negatives, identifying an abstention gap for future development while keeping the frozen test set untouched. [Answerability analysis](../evaluation/reports/phase5a/public-safety.json)
