# Phase 4X handoff

Phase 4X closes at the development boundary. Paid expenditure was ₹0. No hosted model requests or public deployment. All earlier reports and frozen Phase 4C judgments were preserved. [Results](PHASE_4X_OPTIMIZATION_REPORT.md) · [Research matrix](PHASE_4X_RESEARCH.md) · [44 machine-readable reports](../evaluation/reports/phase4x/)

## Operating decision

* For longer scientific passages the strongest validated balance was **MiniLM L4 FP32 on DirectML**. The full retrieval function reached 281 ms science and 274 ms nutrition p95. FiQA confirmation was less decisive and measured scoring alone above 300 ms. This is an opt-in Windows backend.
* For short concurrent requests use the default **L2 INT8 CPU** service. Uncached four-client throughput went from 22.2 to 88.4 QPS on three generated PDFs. This is local loopback capacity on a small fixture. No production throughput claim.
* Both use the existing normalized MiniLM embedding space, BM25S, equal RRF at 60, 15 candidates per branch and up to 20 pairs. Keep the extractive evidence path. No migration to a new vector space or lexical format is needed. Trained students, neural sparse, alternative embeddings, Qwen and the cascade remain research code.
* Shared readers drain before publication. Incremental builds reuse the previous live generation in the same workspace only. Use `DOCQUERY_READERS=serial`, `DOCQUERY_INCREMENTAL=off`, `RAG_RANKER=L2-int8` and `RAG_THREADS=2` to recover the conservative profile. A restart is required. Model initialization is process-scoped. DirectML setup failures fall back to the CPU artifact and emit `directml_fallback`. A failure during prediction follows the existing degraded retrieval path.
* Unscoped and document-scoped retrieval now honor the requested limit through ten. Answer verification keeps its five-passage budget. The paired publication check confirmed stable text and citation metadata through rebuilds and deletion. A full parse has a new ingestion timestamp. Tests held a reader during deletion and checked retirement and access rejection after publication.

## Recovery and verification

Base `3176d8a55c08c59eae83d1f131de6000e9cbe166`. Each engineering commit was checked against GitHub main after push. These are the implementation and measurement commits preceding this handoff.

|Verified GitHub SHA|Milestone|Push CI|
|---|---|---|
|`817039cf413ada68850b14a0b22c451f6e219a10`|Loopback baseline and timings|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52574828757)|
|`3cd0f9a6407e32c877e2e1ff84223d1e6d24e726`|Shared readers and incremental publication|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52575102976)|
|`c8503bde83f0b1fffb95323a849a6236302c4b3f`|Reranker and generation pilots|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52576026951)|
|`aca1a11c1b3b45bbefa81c31513b3cca4a8a668c`|GPU integration and CPU budget|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52577835174)|
|`b62bbf7fcf45ae26ce91a51e5af9ba9bf6999bea`|Students, fixed confirmation and frontiers|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52578821345)|
|`7c574bda9365a6fe7fc74514d97f14f2c02bb30d`|Neural sparse, segmentation and kernels|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52579440858)|
|`29166e433c34723a59566814e96bd0e6697c4e04`|Retrieval depth and paired publication|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52696320573)|

The recovered working tree contained the retrieval fix, its regression test and the paired publication experiment. The initial eight-document run exposed the five-result cap. A second run showed that parse timestamps differ by design. The corrected comparison checks all other metadata and exact chunk text, plus the retrieved document set and rejection of the removed ID. A comparison mock was updated to take the requested depth. The recovered fix passed 23 focused tests. The final offline suite at `29166e4` passed **171 tests, zero failures and zero skips** in 37.24 s. Warnings were the existing AnyIO alias and Chroma legacy configuration deprecations. Ruff E9/F63/F7/F82 passed. CI covers a smaller offline subset and the Linux container restart workflow. No GPU is required by CI.

Installed hardware was an AMD Ryzen 7 5800HS with 8 cores, 16 logical CPUs and AVX2, 15.4 GiB visible RAM, and a GeForce RTX 3050 Laptop GPU with about 3.9 GiB free at inspection. The CPU Torch wheel had no CUDA. DirectML device 1 was NVIDIA on this host. Check adapter order on another machine. Free space initially measured about 144 GiB on E and 10.6 GiB on C. Artifacts, temporary files, private checkpoints and generated indexes stayed under the ignored E-drive project cache. Keep the [4B private deployment restrictions](PHASE_4B_HANDOFF.md). No public exposure or security remediation is implied by these changes.

## Reproduction on the prepared workstation

The following are reference commands for a separate reproduction. Completed reports are preserved. Use the existing JSON directly for review. For a new run use a disposable checkout with fresh Phase 4X output directories. The runners refuse existing published filenames. Preserve the old cache separately and copy only necessary model files and dataset inputs for fresh timings. Within an interrupted run retain the same code, model versions, settings and label when resuming partial checkpoints. Some checkpoints are keyed by run label and query ID. Do not combine different configurations under one label.

Use Python 3.12.4 with the [Phase 2 offline environment](PHASE_2_HANDOFF.md), Phase 3 research dependencies and cached L2/L4/L6 exports. Retain the existing Phase 3 development indexes, deployed per-query records, split manifest, mined triplets, LambdaMART model and HotpotQA development sample. The Phase 3 ready manifests refer to their generation directories. Use the [3A](PHASE_3A.md) and [3B](PHASE_3B_HANDOFF.md) recovery instructions if these are absent. No final test split is required.

```powershell
# After the Phase 2 environment block, including HF_HUB_OFFLINE=1
$p = "$PWD/.phase1/env/Scripts/python.exe"
$cpuPath = "$PWD/.phase1/p4-runtime;$PWD/.phase1/4x/lib"
$env:PYTHONPATH = $cpuPath
$env:RAG_CACHE = "off"
$env:RAG_RANKER = "L2-int8"
$env:RAG_THREADS = "2"
& $p -m pytest -q tests/test_api.py tests/test_snapshot.py tests/test_snapshot_readers.py tests/test_incremental.py tests/test_retrieval.py tests/test_sufficiency.py
& $p -m pytest -q tests
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
```

The patched FastEmbed 0.10.0 overlay precedes the original environment. FAISS CPU 1.16.1 is under `.phase1/4x/lib`. DirectML uses the isolated `onnxruntime-directml==1.24.4` overlay only for GPU commands. Keep both out of the API lock. With no explicit thread setting, L2 INT8 uses four on Windows with at least 16 logical CPUs and otherwise retains the existing two-thread budget. For a private service use the credential setup in [4A](PHASE_4A_HANDOFF.md) and bind only to loopback.

```powershell
# Optional GPU profile, using the measured adapter on this host
$env:PYTHONPATH = "$PWD/.phase1/4x/dml;$cpuPath"
$env:RAG_DML_DEVICE = "1"
$env:RAG_RANKER = "L4-dml"
& $p -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

## Development runners

Use the [asset manifest](../evaluation/phase4x/artifacts.json) for exact hashes and revisions. Only on a machine missing a named public model, `python -m evaluation.phase4x.assets e17` verifies or fetches that key. Other keys are e32, mx, col, gte, splade, sparsefp and qwen. Downloads are sequential and no model code runs remotely. FiQA uses the [BEIR archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) at `.phase1/4x/fiqa.zip`, SHA-256 `32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02`. The adapter opens only development judgments. The local decoder used [llama.cpp b13805 Windows CPU x64](https://github.com/ggml-org/llama.cpp/releases/tag/b13805) under `.phase1/4x/llama`, ZIP SHA-256 `af28a189f4e95251f042aae6cca8a7574164f8bab1f3884db5403ef808d5a1fd`.

Historical serial HTTP measurements came from `817039c` using `evaluation.phase4x.http http-serial`. The shared two-thread run used `3cd0f9a` with label `http-shared`. Use separate processes and preserve the resulting JSON files for frontier analysis. The initial coarse clock probe and overlapping serial2 run remain sensitivity artifacts. Use clean2 as the CPU comparison.

```powershell
$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
$env:RAG_THREADS = "2"
$env:RAG_PAIR_LIMIT = "512"
& $p -m evaluation.phase4x.live clean2
& $p -m evaluation.phase4x.audit
& $p -m evaluation.phase4x.tournament cpu L2-int8 L2-fp32 L2-openvino L4-int8 L6-int8 e17 mx col
& $p -m evaluation.phase4x.tournament pytorch torch
$env:RAG_PAIR_LIMIT = "256"
& $p -m evaluation.phase4x.tournament matched L2-int8 e32
$env:RAG_PAIR_LIMIT = "128"
$env:RAG_THREADS = "1"
& $p -m evaluation.phase4x.tournament single L2-int8
$env:RAG_THREADS = "4"
& $p -m evaluation.phase4x.tournament short L2-int8
$env:RAG_PAIR_LIMIT = "512"
& $p -m evaluation.phase4x.live tuned4
& $p -m evaluation.phase4x.http http-final
& $p -m evaluation.phase4x.publication
& $p -m evaluation.phase4x.student
& $p -m evaluation.phase4x.cascade validation

$env:PYTHONPATH = "$PWD/.phase1/4x/dml;$cpuPath"
$env:RAG_THREADS = "2"
$env:RAG_DML_DEVICE = "1"
& $p -m evaluation.phase4x.tournament gpu dml
$env:RAG_RANKER = "L2-dml"
& $p -m evaluation.phase4x.live directml
$env:RAG_RANKER = "L4-dml"
& $p -m evaluation.phase4x.live gpu4
& $p -m evaluation.phase4x.http http-gpu
$env:RAG_RANKER = "L6-dml"
& $p -m evaluation.phase4x.live gpu6

$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase4x.agreement
& $p -m evaluation.phase4x.data
& $p -m evaluation.phase4x.select
$env:RAG_THREADS = "4"
& $p -m evaluation.phase4x.cascade external
& $p -m evaluation.phase4x.cascade fiqa
$env:PYTHONPATH = "$PWD/.phase1/4x/dml;$cpuPath"
$env:RAG_THREADS = "2"
& $p -m evaluation.phase4x.gpu_confirm

$env:PYTHONPATH = $cpuPath
& $p -m evaluation.phase4x.branches lexical
& $p -m evaluation.phase4x.branches indexes
& $p -m evaluation.phase4x.kernels
& $p -m evaluation.phase4x.probes
foreach ($split in "validation","external") {
    & $p -m evaluation.phase4x.neural $split
    & $p -m evaluation.phase4x.neural $split sparsefp
}
& $p -m evaluation.phase4x.bridges
& $p -m evaluation.phase4x.generate
& $p -m evaluation.phase4x.reliability
& $p -m evaluation.phase4x.frontiers
```

The original run used staged screening and some background work overlapped the confirmation and neural pilots. Timing variation is expected. Do not tune again on FiQA and present it as unseen. The complete Windows service, model caches and generated PDF stores are local. Git contains source and compact reports only. Stop at Phase 4X.
