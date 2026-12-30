# Phase 4Y handoff

[Optimization report and résumé metrics](PHASE_4Y_OPTIMIZATION_REPORT.md) · [Recovery checkpoint](PHASE_4Y_CHECKPOINT.md) · [Research matrix](PHASE_4Y_RESEARCH_MATRIX.md) · [Machine-readable results](../evaluation/reports/phase4y/)

## Runtime profiles

|Profile|Configuration and recovery|
|---|---|
|Default CPU|MiniLM embeddings, BM25S, equal-weight RRF, L2 INT8 reranking and the compact retrieval-only document view. Set `DOCQUERY_RETRIEVAL_VIEW=off` to restore full snapshot loads. The compact view is keyed by generation and file identity and evicted on purge.|
|Optional CUDA L4|Set `RAG_RANKER=L4-cuda` and use the isolated Torch overlay below. The pinned L4 checkpoint must be cached locally. Run readiness before submitting requests. Initialization failure falls back to L2 INT8 and records `cuda_fallback`. For CPU rollback, unset the overlay and set `RAG_RANKER=L2-int8`.|
|Optional burst capacity|Set `DOCQUERY_REQUEST_QUEUE=12` for the tested four-worker profile. Unset it to restore four waiting slots. The accepted range is 0–12. Request deadlines and the workspace request quota still apply. At 16 clients the larger queue increased success count and successful p95.|
|Experimental fusion|Set `RAG_FUSION=agreement` for the candidate-fusion trial. Unset branch-depth and damping overrides first. Set `RAG_FUSION=rrf` to restore the standard profile.|
|Offline experiments|Keep SPLADE, MaxSim, GTE, trained encoders, confidence gates, alternate indexes and Qwen QA in the research environment. The report explains the quality and latency trade-offs.|

Restart the service for profile changes. Keep authentication and loopback binding from the [4B handoff](PHASE_4B_HANDOFF.md). No index migration is required. Spend was ₹0. Frozen final judgments were preserved and Phase 4C remains pending.

## Reproduction environment

The reference host used Windows, Ryzen 7 5800HS (8 cores / 16 threads), 16.54 GB RAM, RTX 3050 Laptop (4,096 MiB VRAM, driver 566.07) and about 153 GB free on E. Python 3.12.4, FastEmbed 0.10.0, Chroma 1.5.9, BM25S 0.3.17, ORT 1.32.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Transformers 5.24.1, Tokenizers 0.23.3, FAISS CPU 1.16.1, MLflow 3.19.0 and llama.cpp b13805 CPU. CUDA training and serving used Torch 2.6.0+cu124. DirectML uses the separate ORT overlay described in the [4X handoff](PHASE_4X_HANDOFF.md).

Use the Phase 2 exports, 4X model pins, Phase 3 ready indexes and train/dev archives, fit mining data, deployed and tuned4/gpu4 rankings, FiQA confirmation pools and HotpotQA dev24 from earlier milestones. Generated indexes and caches stay under ignored `.phase1`. Model hashes and revisions are in the [4Y manifest](../evaluation/phase4y/manifest.json) and [4X manifest](../evaluation/phase4x/artifacts.json). On a prepared workstation the experiments run offline. If inputs are missing, recover them with the [4X instructions](PHASE_4X_HANDOFF.md). A bare clone lacks the cached inputs.

Published JSON is write-once. To reproduce all measurements, use a fresh clone with the prior inputs and empty 4Y results and working directories. Preserve the archival repository. To resume a partial run, reuse the same environment, fixture, model and checkpoint label. The 1k repair result is for a previously orphaned fixture. A fresh store registers before startup and needs no repair.

```powershell
# From the project root and the prepared 4X CPU environment.
$p = "$PWD/.phase1/env/Scripts/python.exe"
$cpuPath = "$PWD/.phase1/p4-runtime;$PWD/.phase1/4x/lib"
$env:PYTHONPATH = $cpuPath
$env:HF_HOME = "$PWD/.phase1/hf"
$env:FASTEMBED_CACHE_PATH = "$PWD/.phase1/fastembed"
$env:TIKTOKEN_CACHE_DIR = "$PWD/.phase1/tokens"
$env:UV_CACHE_DIR = "$PWD/.phase1/uv"
$env:TEMP = "$PWD/.phase1"
$env:TMP = $env:TEMP
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:ANONYMIZED_TELEMETRY = "False"
$env:PYTHON_DOTENV_DISABLED = "1"
$env:OPENAI_API_KEY = ""
$env:GROQ_API_KEY = ""
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONHASHSEED = "0"
$env:RAG_RANKER = "L2-int8"
$env:RAG_CACHE = "off"
$env:RAG_FUSION = "rrf"
$env:DOCQUERY_REQUEST_QUEUE = "4"
$env:DOCQUERY_REQUEST_WORKERS = "4"

# Only when the pinned artifacts or isolated Torch wheel are missing.
& $p -m evaluation.phase4y.assets
uv pip install --python $p --target .phase1/4y/cuda --no-deps --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124

& $p -m evaluation.phase4y.diagnosis
foreach ($name in "nfcorpus","scifact","finance") { & $p -m evaluation.phase4y.candidates $name }
$env:RAG_FUSION = "agreement"
& $p -m evaluation.phase4y.agreement
$env:RAG_FUSION = "rrf"
& $p -m evaluation.phase4y.mine
& $p -m evaluation.phase4y.panel
& $p -m evaluation.phase4y.late
& $p -m evaluation.phase4y.late finance
& $p -m evaluation.phase4y.confidence
foreach ($mode in "prepare","large","small") { & $p -m evaluation.phase4y.qa $mode }
& $p -m evaluation.phase4y.judge

foreach ($n in 1000,10000) { & $p -m evaluation.phase4y.store $n }
$env:DOCQUERY_RETRIEVAL_VIEW = "off"
foreach ($n in 1000,10000) { & $p -m evaluation.phase4y.serve $n cpu }
$env:DOCQUERY_RETRIEVAL_VIEW = "on"
foreach ($n in 1000,10000) { & $p -m evaluation.phase4y.serve $n view }
foreach ($n in 1000,10000,50000,100000) { & $p -m evaluation.phase4y.scale $n }
foreach ($n in 1000,10000) { & $p -m evaluation.phase4y.updates $n }

$env:PYTHONPATH = "$PWD/.phase1/4x/dml;$cpuPath"
$env:RAG_RANKER = "L4-dml"
$env:RAG_DML_DEVICE = "1"
& $p -m evaluation.phase4y.serve 10000 dml

$env:PYTHONPATH = "$PWD/.phase1/4y/cuda;$cpuPath"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
& $p -m evaluation.phase4y.train
& $p -m evaluation.phase4y.gpu
$env:RAG_RANKER = "L4-cuda"
foreach ($n in 1000,10000) { & $p -m evaluation.phase4y.serve $n cuda }
& $p -m evaluation.phase4y.admission

$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase4y.charts
& $p -m pytest -q tests -ra
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation

# Optional local SQLite MLflow readback using the prepared dependencies.
$env:PYTHONPATH = "$PWD/.phase1/tracking/Lib/site-packages"
$env:MLFLOW_ENABLE_TELEMETRY = "false"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
& $p -m evaluation.phase4y.track
$env:PYTHONPATH = $cpuPath
```

MLflow verified 2,916 metrics across 26 JSON reports with matching artifact fingerprints and local run IDs. The run database is `.phase1/mlflow.db`, and the local ID manifest is `.phase1/4y/tracking.json`. The report JSON and scripts are sufficient for reviewing results without that database. Local regression passed **180 tests** with two upstream deprecation warnings. GitHub CI includes selected offline tests and a container smoke test. GPU parity and timing were measured on this workstation.

## Verified milestones

|GitHub main commit|Milestone|GitHub workflow|
|---|---|---|
|`8d781408d02226b8e1a70d289f8fddf769ca454e`|Development diagnosis|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52698625884)|
|`35c0a1c0fc9e1cc9b3b6c9b0d3b43f598c092811`|Candidate fusion and FP32 SPLADE|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52699434049)|
|`adabcf1577f660fed434f89bb77b5005561e6ace`|MaxSim and confidence calibration|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52699887344)|
|`bb9645b084fa793cf62acdb86c1f5f2486015d57`|Evidence-grounded Qwen comparison|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52700629153)|
|`8e97276a95a26e7f1407899ea44b15c1d1223f46`|Compact view and scaling|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52701543663)|
|`e3a9405045da0b51c859ebdff814a4e8d381ce20`|MiniLM training and transfer checks|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52702667992)|
|`f457815f4c884f90f2cf79e945a87229de73f6fa`|CUDA FP16 profile|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52702942404)|
|`17d19ec81d923583a399f948a1d0820aa28d5a90`|Bounded admission and deadline handling|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52747043539)|

Find the closeout SHA with `git log -1 --format=%H -- docs/PHASE_4Y_HANDOFF.md`. Compare to `git ls-remote origin refs/heads/main` to verify the remote. The closeout push triggers its own GitHub Actions run.
