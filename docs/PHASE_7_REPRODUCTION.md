# Phase 7 execution guide

Run from a disposable copy of the repository on Windows, with local caches on E. The published JSON files are evidence. Use a separate working copy and output directory for replications. Preserve the published `freeze.json` when replaying G. The runner checks code and input fingerprints. A and the historical comparison require the [Phase 4C caches](PHASE_4C_HANDOFF.md), including private rank checkpoints, SciFact/NFCorpus vector blocks and the FiQA matrix. [Phase 4Y](PHASE_4Y_HANDOFF.md) and [Phase 4X](PHASE_4X_HANDOFF.md) document the two overlays and pinned local assets. Use the archived dependencies, Torch 2.6.0+cu124, Python 3.12.4, a CUDA GPU and sufficient disk space. Do not install training dependencies into the service.

## Environment

```powershell
$p = "$PWD/.phase1/env/Scripts/python.exe"
$cpuPath = "$PWD/.phase1/p4-runtime;$PWD/.phase1/4x/lib"
$env:PYTHONPATH = "$PWD/.phase1/4y/cuda;$cpuPath"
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
$env:RAG_RANKER = "L4-cuda"
$env:RAG_CACHE = "off"
$env:TEMP = "$PWD/.phase1"
$env:TMP = $env:TEMP
```

Use default MiniLM embeddings, RRF, 15/15 branch depths, 20 reranking candidates and 512 pair tokens. Start with a clean shell. No remote inference, user PDFs, keys or paid resources are needed. Use explicit public downloads only when missing. `assets` verifies pinned Hugging Face config, tokenizer and safetensors hashes. The rest of the runs use local models. Also supply the cached BGE-small ONNX, E5 small and base v2, MiniLM L2/L4/L6 exports and L4 Torch snapshot, 4X `col`, `e32`, `sparsefp`, `qwen` and the CPU llama.cpp binary. The [4X manifest](../evaluation/phase4x/artifacts.json), [dense revisions](../evaluation/phase7/dense.py) and [7 receipts](../evaluation/reports/phase7/) identify them.

```powershell
& $p -m evaluation.phase7.assets granite ettin teacher
foreach ($d in "arguana","scidocs") {
  $file = ".phase1/7/$d.zip"
  if (!(Test-Path $file)) {
    curl.exe -fSL "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$d.zip" -o $file
  }
  Get-FileHash -Algorithm SHA256 $file
}
```

Compare against [the frozen archive hashes](../evaluation/reports/phase7/freeze.json). These are public BEIR resources with separate source terms. Keep archives private and unmodified. Before freeze only `prepare` reads the reserved archives, and only the corpus member. The runner expects the checkout-relative paths in older cached manifests to resolve.

## Development and calibration

```powershell
& $p -m evaluation.phase7.diagnosis
& $p -m evaluation.phase7.candidates mini bm25 technical tuned title plus char small base granite splade bge
& $p -m evaluation.phase7.fusion
& $p -m evaluation.phase7.tournament granite 20 12 L2-int8 L6-int8 e32 late
& $p -m evaluation.phase7.tournament granite 200 8 L4-cuda
& $p -m evaluation.phase7.tournament granite 20 24 teacher
foreach ($b in "granite","duo") {
  & $p -m evaluation.phase7.tournament $b 50 64 L4-cuda
  & $p -m evaluation.phase7.tournament $b 20 64 ettin
}
& $p -m evaluation.phase7.residual
& $p -m evaluation.phase7.transform generate heading fixed sentence feedback multi hyde query2doc combine
& $p -m evaluation.phase7.semantic
& $p -m evaluation.phase7.mine
& $p -m evaluation.phase7.train embed rerank
& $p -m evaluation.phase7.ltr
& $p -m evaluation.phase7.transform hyde-full query2doc-full combine-full
& $p -m evaluation.phase7.combine
foreach ($b in "hybrid","hardmix") {
  & $p -m evaluation.phase7.tournament $b 50 64 L4-cuda
  & $p -m evaluation.phase7.combine $b L4-cuda 50
  & $p -m evaluation.phase7.tournament $b 20 64 ettin
  & $p -m evaluation.phase7.combine $b ettin 20
}
& $p -m evaluation.phase7.select shortlist
& $p -m evaluation.phase7.select calibrate
& $p -m evaluation.phase7.summary
foreach ($profile in "fast","granite") {
  & $p -m evaluation.phase7.prepare $profile arguana scidocs
}
& $p -m evaluation.phase7.freeze
```

The training stage creates private projection weights and reranker deltas. The projection loader checks the corresponding training receipt. Retain that receipt and its weights together. Different devices and numerical libraries may change low-order bits, hard negative selection, tie order or chosen profiles. Document differences before claiming reproduction. Only run training for a fresh replication. For resumption, use the checkpoint and continue at the missing stage. Do not mix caches across different code or model revisions. Raw scores, outputs, generated text, weights, Chroma and sparse indexes live under ignored `.phase1`. Named stage scripts also produce exploratory ablations beyond the frozen short list.

## Confirmation and disclosed regression

Commit the selected specification before accessing the test labels. Existing result files short-circuit the corresponding evaluation. For a repeat, use a clean output tree with the frozen specification, model manifests, matching projection receipt and corpus index receipts. Preserve the original. Use one profile at a time on an otherwise idle host.

```powershell
$env:RAG_THREADS = "4"
$env:DOCQUERY_RETRIEVAL_VIEW = "on"
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase7.confirm cpu arguana scidocs
$env:RAG_RANKER = "L4-cuda"
foreach ($arm in "fast","balanced","maximum","bare","hybrid") {
  & $p -m evaluation.phase7.confirm $arm arguana scidocs
}
& $p -m evaluation.phase7.audit
& $p -m evaluation.phase7.ablation
& $p -m evaluation.phase7.results confirmation
foreach ($arm in "balanced","maximum") {
  & $p -m evaluation.phase7.confirm $arm scifact nfcorpus fiqa
}
& $p -m evaluation.phase7.results historical
& $p -m evaluation.phase7.chart
```

Only the historical CPU and L4 arms come from [the original archive](../evaluation/reports/phase4c/retrieval.json). Historical timing is descriptive. The runner warms once, times serial retrieval calls, then writes per-query checkpoints and joins judgments. An interrupted run resumes using the same profile, code and corpus signature. Failed requests receive empty rankings and remain in the quality and throughput denominators. Hardware contention and warm-up matter. Do not compare online service throughput with these serial offline calls.

Regenerate the [Markdown comparison](PHASE_7_RESULTS.md) with `& $p -m evaluation.phase7.tables` after both summaries and the charts. The FiQA Granite index was prepared in advance with `evaluation.phase7.dense.index` on `evaluation.phase4c.data.load("fiqa")[0]` in archive order, using the same content-addressed blocks loaded by `confirm`. The comparison runner constructs missing blocks. The separate index receipt records accumulated initial construction time. The 4C fixtures remain untouched.

See the [handoff](PHASE_7_HANDOFF.md) for integration and regression checks.
