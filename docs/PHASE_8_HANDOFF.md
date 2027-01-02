# Phase 8 engineering handoff

[Decision and limitations](PHASE_8_OPTIMIZATION_REPORT.md) · [Benchmark dashboard](PHASE_8_RESULTS.md) · [Research](PHASE_8_RESEARCH_MATRIX.md) · [Recovery ledger](PHASE_8_CHECKPOINT.md) · [Ranked résumé claims](RESUME_METRICS.md) · [Architecture](ARCHITECTURE.md)

## Release boundary

Keep the service private. CPU defaults, Phase 7 commands, authentication, persistent generation publication and the existing answer guard remain available. Do not expose the older unresolved security advisories or assume the burst-load limitations have disappeared. All experiments used local compute and zero paid inference. No stable environment upgrades are required.

Use **replay** for warm retrieval on trusted private workspaces when a full source checkout, the isolated CUDA runtime and Granite assets are present. The new reader is a paragraph-level research result. It has no permission to override application abstention or citation checks. Do not deploy the depth-32 challenger, compressed index, adapter, routing policy, graph expansion or generated answer probe. All confirmation questions are now disclosed. Future optimization requires a different lock.

## Enable and roll back

Use Windows PowerShell in the repository root. Start with the environment block from [Phase 7](PHASE_7_REPRODUCTION.md#environment). Use the same private API token configuration and loopback-only launch procedure as the [README](../README.md). Never paste credentials into a benchmark command.

```powershell
# Only if the verified local Granite files are missing
& $p -m evaluation.phase7.assets granite

# Retain standard CPU reranking when GPU retrieval is unavailable
$env:RAG_RANKER = "L2-int8"
$env:RAG_CACHE = "on"
$env:RAG_RETRIEVAL_PROFILE = "replay"
& $p -m streamlit run frontend/app.py --server.address 127.0.0.1
```

For FastAPI, set the same variables in the private server shell before launching it. The CPU Docker image does not include the research package. It should stay on standard retrieval. The Streamlit environment must also have its existing UI dependencies. Switching the environment variable requires restarting the process. Set it to **standard** and remove the CUDA overlay to return to the original service. No reindex or schema migration is needed. A first query loads the model, builds an in-memory matrix for the generation and captures the length bucket. Cold latency can exceed service deadlines on larger documents. The profile is single-caller and falls back on contention. A diagnostic fallback flag is available inside retrieval. API users should not infer that a successful response proves GPU execution. The matrix TTL is 900 seconds and only one generation is retained.

## Reproduction

For analysis only, the final checkout and Python environment can recompute all tables without local models. Run in a disposable copy. The reporting modules write derived files. Compare to the original using git diff.

```powershell
$p = "$PWD/.phase1/env/Scripts/python.exe"
& $p -m evaluation.phase8.reporting.results
& $p -m evaluation.phase8.reporting.sensitivity
& $p -m evaluation.phase8.reporting.dashboard
```

For local model replication, start a separate working copy and use the Phase 7 environment block, Python 3.12.4, Torch 2.6.0+cu124 and the existing Transformers overlay. Keep large caches under .phase1 on E. The recorded laptop has 4 GiB VRAM and about 16 GB RAM. Exact timings depend on power, contention and warm-up. Only download missing public artifacts and check the pinned receipts. No private data or access tokens are needed for research.

* [Phase 7 setup](PHASE_7_REPRODUCTION.md) lists BEIR archive locations, Granite, L4 CUDA and private training prerequisites. Reuse the existing Granite blocks, mined pairs, train-embeddings and mixed projection. For a fresh development replication, follow the referenced mining and projection steps in isolation. [Legacy model receipts](../evaluation/phase4x/artifacts.json) cover ColBERT, sparse expansion and Qwen2.5. Local llama.cpp is needed only for generated answers.
* [Lock](../evaluation/reports/phase8/lock.json), [archive checks](../evaluation/phase4c/data.py), [SQuAD2 and HotpotQA](../evaluation/phase4c/qa_data.py) and [model downloader](../evaluation/phase8/assets.py) identify data and immutable revisions. Record exact versions alongside any new result. No GPU dependency enters the API lock.
* The following is the full stage order for a new research replication. The public frozen record is immutable evidence. In a disposable copy, place prior output receipts outside the runner's output path before a new run, retaining the public lock and asset manifests. Do not remove the original working project's caches. For exact confirmation replay alone, keep the committed freeze, lock, selection, H and model receipts byte-equivalent after newline normalization. Use a clean private .phase1/8/runs and keep existing I-*.json predictions outside the temporary output directory so the runner does not short-circuit. Do not rerun calibration first, since H includes machine timings.

```powershell
& $p -m evaluation.phase8.protocol
& $p -m evaluation.phase8.assets compact decoder reader
& $p -m evaluation.phase8.embeddings granite compact decoder
& $p -m evaluation.phase8.tokens
& $p -m evaluation.phase8.late
& $p -m evaluation.phase8.routing
& $p -m evaluation.phase8.student
& $p -m evaluation.phase8.ranking
& $p -m evaluation.phase8.graph
& $p -m evaluation.phase8.speed
& $p -m evaluation.phase8.verify
& $p -m evaluation.phase8.generated
& $p -m evaluation.phase8.selection
& $p -m evaluation.phase8.finalists
& $p -m evaluation.phase8.confirm freeze
# Stop on any mismatch. Preserve all historical artifacts.
& $p -m evaluation.phase8.confirm arguana scidocs
& $p -m evaluation.phase8.confirm history
& $p -m evaluation.phase8.confirm qa generate
& $p -m evaluation.phase8.reporting.audit
& $p -m evaluation.phase8.reporting.results
& $p -m evaluation.phase8.reporting.sensitivity
& $p -m evaluation.phase8.reporting.dashboard
& $p -m evaluation.phase8.reporting.integration
```

The frozen ranker verifies the code and lock before opening labels. Stage paths include per-block embeddings, token blocks, query-specific logits, epoch states with optimizer and RNG, per-question generation and verification records, and stamped final runs. Preserve partial files when resuming the same sources. Missing reports can be aggregated from existing predictions. Use a fresh cache for any code, model or cohort changes. No secret, document, index or weight belongs in Git.

## Verification

The [application commit](https://github.com/rsharma2be23-cloud/DocQuery-AI/commit/0336afadb0485d54c59622bb21520abdcdb171a2) passed [GitHub Actions](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/53263191316), both offline and container jobs. The [real PDF lifecycle](../evaluation/reports/phase8/pdf.json) used two generated PDFs, the real GPU encoder, a second workspace, profile switching, app recreation in-process and deletion. It verified a page-two cited answer. This is an integration smoke check, not a cold OS restart benchmark. The suite passed **231 tests** with Starlette and Chroma deprecations and an inaccessible local pytest cache warning. [Verification receipt](../evaluation/reports/phase8/verification.json)

```powershell
# In a fresh CPU shell use the same offline settings, without RAG_CACHE,
# RAG_RANKER or RAG_RETRIEVAL_PROFILE overrides
$env:PYTHONPATH = "$PWD/.phase1/p4-runtime;$PWD/.phase1/4x/lib"
& $p -m pytest -q tests -ra
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
git rev-parse HEAD
git ls-remote origin HEAD refs/heads/main
```

The last checkpoint commit and [workflow list](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/workflows/regression.yml) identify the documentation closeout. Use the commit-specific CI result for release evidence. No deployment was performed.
