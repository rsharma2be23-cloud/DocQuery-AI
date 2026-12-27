# Phase 2 handoff

[Measured results and limitations](RETRIEVAL_OPTIMIZATION_REPORT.md) · [Engineering ledger](ENGINEERING_PROGRESS.md) · [Phase 1 baseline](../BASELINE_REPORT.md)

## Experiment setup

Use Windows, Python 3.12.4 and the CPU packages from `requirements-phase2.txt`. Keep the Phase 1 directories and reports. The default offline setup reuses the SciFact archive, Hugging Face snapshots, FastEmbed models and ONNX exports already under `.phase1`. [Pinned dependencies and archive checksums](ENGINEERING_PROGRESS.md)

```powershell
$p = "$PWD/.phase1/env/Scripts/python.exe"
$env:HF_HOME = "$PWD/.phase1/hf"
$env:FASTEMBED_CACHE_PATH = "$PWD/.phase1/fastembed"
$env:TIKTOKEN_CACHE_DIR = "$PWD/.phase1/tokens"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:PYTHON_DOTENV_DISABLED = "1"
$env:GROQ_API_KEY = ""
$env:OPENAI_API_KEY = ""
$env:ANONYMIZED_TELEMETRY = "False"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONHASHSEED = "0"
$env:TEMP = "$PWD/.phase1"
$env:TMP = $env:TEMP
$env:PYTEST_ADDOPTS = "--basetemp=.phase1/pytest-$([guid]::NewGuid()) -p no:cacheprovider"
& $p -m pytest -q tests
& $p -m evaluation.runners.smoke
```

If the environment launcher points to an unavailable interpreter, restore Python 3.12.4 and re-create the environment or repoint its local `pyvenv.cfg` at the compatible base. The resume used the existing packages and model snapshots.

## Verification on recovery

GitHub `refs/heads/main` and local `HEAD` matched `12f2bb654d4de33eb6598d0c31ee53421ae89340` at recovery. All earlier local main commits were reachable from that verified tip. The GitHub connector returned zero push workflows and zero commit status entries for that tip.

| Commit | Milestone |
|---|---|
| `24a400d` | CPU profiling, model and Chroma resource reuse |
| `6887499` | BM25S and validated sparse persistence |
| `8550530` | Bounded parallel retrieval |
| `b16e85a` | ONNX Runtime and INT8 reranking |
| `12f2bb6` | Tokenizer-aware chunking and parent expansion |
| `a7de1bdda5645519bb355da7d59cedb77b103e1b` | Five encoder trials and MiniLM 4/2 default |
| `ea4b402c683572d8318628e7daa19783ad5a6819` | Deterministic contextual indexing with original evidence |
| `e8acc90b44a587511e38bb9d418da6359e225cc6` | HNSW configuration and exact-neighbor comparison |
| `ecfc93a58324480ee421963c67bff24a41d51b24` | Fusion alternatives, bounded caches and incremental upload indexing |
| `0c38190f199d1884cd9c642a4a83c50c7fe12746` | Optuna, ablations, independent confirmation and final application benchmark |

Every new commit in the ledger was independently verified against GitHub's branch tip immediately after its push. GitHub returned no push workflow runs or commit statuses for the reported milestones.

## Reproduce or resume the measured experiments

The resumed runners in the PowerShell block below preserve completed reports. Use a different output path for comparisons with changed parameters. The retained Phase 1 profiles, original baseline reports and cached models are independent from the paths below.

To prepare the offline L2 INT8 artifact, run `& $p -m evaluation.phase2.export 2` with the trusted L2 checkpoint cached. The exporter returns immediately if the existing artifact manifest and checksums match. The application automatically prefers this artifact and falls back to the cached PyTorch L6 checkpoint when the export is unavailable.

The early profiling, lexical, branch and chunk runners write fixed report names. Reproduce those figures in disposable checkouts at the corresponding ledger commits, with the approved SciFact archive under each checkout's `.phase1` directory and the model and tokenizer cache variables pointing at the existing absolute paths. Start each variant in a fresh process. These are the historical entry points.

| Stage | Commands after the offline setup |
|---|---|
| CPU profile | `& $p -m evaluation.phase2.profile` |
| Lexical | `& $p -m evaluation.phase2.lexical <variant>` with `reference` first, followed by `partial`, `bm25s` and `numba` |
| Branch execution | `& $p -m evaluation.phase2.branches` |
| Pair scoring | `& $p -m evaluation.phase2.export <depth>` for 2, 4 and 6, then `& $p -m evaluation.phase2.pairs`. Run `& $p -m evaluation.phase2.ranking <backend>` for `torch` first, followed by `L6-fp32`, `L6-int8`, `L6-openvino`, `L4-int8` and `L2-int8`. Set `RAG_PAIR_BATCH` and `RAG_THREADS` to the values in each report filename. |
| Tokenization | `& $p -m evaluation.phase2.chunks` |

```powershell
$env:RAG_EMBED_BATCH = "8"
$env:RAG_EMBED_THREADS = "1"
foreach ($model in "mini","bge-small","e5-small","bge-base","e5-base") {
    & $p -m evaluation.phase2.embeddings $model
}
$env:RAG_EMBED_THREADS = "2"
foreach ($batch in "4","16") {
    $env:RAG_EMBED_BATCH = $batch
    & $p -m evaluation.phase2.embeddings mini
}
Remove-Item Env:RAG_EMBED_BATCH,Env:RAG_EMBED_THREADS
foreach ($mode in "off","dense","lexical","both","off-rerank","rerank") {
    & $p -m evaluation.phase2.contextual $mode
}
& $p -m evaluation.phase2.ann --profile standard
& $p -m evaluation.phase2.updates
$env:RAG_RANKER = "auto"
& $p -m evaluation.phase2.tune --trials 12 --screen 4
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase2.confirm evaluation/reports/phase2/optuna-8c455535bd2d-12.json
$env:RAG_CACHE = "off"
& $p -m evaluation benchmark B2 --root . --archive .phase1/scifact.zip --out .phase1/application-light-reproduction.json
```

Optuna checkpoints live in `.phase1/phase2/optuna-v1.sqlite`. Running the same trial budget and settings resumes unfinished work. Choose a higher trial budget to extend the study. Keep the SQLite file if the process is interrupted. The stored study also has a separate screening stage with median pruning and a heartbeat for interrupted trials. Report JSON and the chart under `evaluation/reports/phase2` are the portable outputs.

On a rebuild, set `RAG_CONTEXTUAL` to `off`, `dense`, `lexical` or `both`. HNSW parameters apply when a new collection is built and are configurable through `RAG_HNSW_SPACE`, `RAG_HNSW_EF_SEARCH`, `RAG_HNSW_EF_CONSTRUCTION`, `RAG_HNSW_MAX_NEIGHBORS` and `RAG_HNSW_THREADS`. The default retains the Chroma settings measured in the sweep. Different encoder models use separate collections. Keep `RAG_ENCODER` fixed for the life of a process and build a fresh collection after changing it.

`RAG_FUSION`, `RAG_RRF_K`, `RAG_DENSE_WEIGHT`, `RAG_MMR_LAMBDA`, `RAG_DENSE_K`, `RAG_SPARSE_K` and `RAG_RERANK_CANDIDATES` override application search options. `RAG_CACHE=off` measures uncached runs. Exact lookup and pair-score memoization require an immutable generation scope. `RAG_SEMANTIC_CACHE=on` additionally enables guarded semantic reuse. This option remains disabled in the application defaults.
