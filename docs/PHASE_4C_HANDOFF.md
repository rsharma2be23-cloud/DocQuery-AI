# Phase 4C engineering handoff

[Evaluation report](PHASE_4C_EVALUATION_REPORT.md) · [Dashboard](phase4c-dashboard.html) · [Protocol](PHASE_4C_PROTOCOL.md) · [Checkpoint](PHASE_4C_CHECKPOINT.md) · [JSON outputs](../evaluation/reports/phase4c/)

## Environment and models

Use the prepared 4Y Windows environment, with Python 3.12.4 and cached models. Phase 4C evaluates the verified 4Y application without changing deployment profiles. Keep the private-service restrictions from Phase 4B. Continue to use the 4Y handoff for model hashes, expected dependency versions, CUDA overlay installation and rollback. The original baseline requires the detached `93fb2f1` checkout at `.phase1/original`. Use its underlying FastEmbed 0.8.0 environment without the updated FastEmbed overlay. The legacy LangChain embedding wrapper cannot import the newer FastEmbed API. CPU and CUDA production runs retain the 4Y FastEmbed 0.10.0 overlay. [4B](PHASE_4B_HANDOFF.md) · [4Y](PHASE_4Y_HANDOFF.md)

The reference workstation used Windows 11, eight physical CPU cores and 16 logical CPUs, 16.54 GB RAM and a GeForce RTX 3050 Laptop GPU with 4,096 MiB VRAM and driver 566.07. CPU serving used ONNX Runtime 1.32.0 and CUDA used the isolated Torch 2.6.0+cu124 overlay. The environment fingerprint records the API lock hash and the benchmark dependency versions. [Environment](../evaluation/reports/phase4c/environment.json)

For a new reproduction, supply the archived inputs below in a disposable checkout. Preserve historic results. Keep private checkpoints, corpora, decodes and local index files out of Git. Existing checkpoints can be resumed from the same root and profile. Never mix outputs from different model or corpus revisions. Use the machine-readable manifests to compare dataset and cohort fingerprints.

|Input|Expected cache path and source|
|---|---|
|BEIR archives| `.phase1/scifact.zip`, `.phase1/nfcorpus.zip`, `.phase1/4x/fiqa.zip`. Verified archive hashes in the runner. [BEIR repository](https://github.com/beir-cellar/beir)|
|SQuAD 2.0 validation and train for overlap audit| `.phase1/4c/squad-dev.json`, `.phase1/4c/squad-train.json`. [Validation](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json) · [Train](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json)|
|HotpotQA distractor validation| `.phase1/4c/hotpot-dev.parquet`. The original university download did not resolve. The pinned parquet mirror has article titles, sentences and support annotations. [Mirror revision](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor)|
|FinQA test| `.phase1/4c/finqa-test.json`. The runner refuses a hash mismatch. [Upstream file](https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json)|
|Prior local benchmark caches|Phase 3 SciFact/NFCorpus vector blocks and ready manifests, FinQA dev and Hotpot dev24, Phase 4X FiQA vectors, Phase 4Y 10k HTTP fixture and training triplets. See the relevant handoffs.|
|QA decoder|Phase 4Y pinned Qwen 1.5B Q4_K_M and Phase 4X llama.cpp CPU server. The runner binds a private randomized loopback port and uses an ephemeral token.|

## Commands

Use the 4Y handoff's CPU environment block first. Leave experimental settings unset. Set `RAG_FUSION=rrf`, `RAG_THREADS=4`, `RAG_CACHE=off`, `DOCQUERY_RETRIEVAL_VIEW=on`, `DOCQUERY_REQUEST_WORKERS=4`, `DOCQUERY_REQUEST_QUEUE=4` and `DOCQUERY_REQUEST_SECONDS=15`. Start every measured serving profile in a fresh process and minimize other system load. Configuration and dataset hashes must match the protocol.

```powershell
$p = "$PWD/.phase1/env/Scripts/python.exe"
$cpuPath = "$PWD/.phase1/p4-runtime;$PWD/.phase1/4x/lib"
$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase4c.data
& $p -m evaluation.phase4c.qa_data
& $p -m evaluation.phase4c.audit
& $p -m evaluation.phase4c.index fiqa
foreach ($domain in "scifact", "nfcorpus", "fiqa") { & $p -m evaluation.phase4c.rank cpu $domain }

$env:PYTHONPATH = ""
foreach ($domain in "scifact", "nfcorpus", "fiqa") { & $p -m evaluation.phase4c.rank b1 $domain }
& $p -m evaluation.phase4c.timing b1

$env:PYTHONPATH = $cpuPath
& $p -m evaluation.phase4c.qa prepare
& $p -m evaluation.phase4c.qa decode
& $p -m evaluation.phase4c.qa_report
& $p -m evaluation.phase4c.timing cpu
& $p -m evaluation.phase4c.serve

$env:PYTHONPATH = "$PWD/.phase1/4y/cuda;$cpuPath"
$env:RAG_RANKER = "L4-cuda"
foreach ($domain in "scifact", "nfcorpus", "fiqa") { & $p -m evaluation.phase4c.rank cuda $domain }
& $p -m evaluation.phase4c.timing cuda
& $p -m evaluation.phase4c.serve

$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase4c.environment
& $p -m evaluation.phase4c.rank_report
& $p -m evaluation.phase4c.profile_report
& $p -m evaluation.phase4c.dashboard
& $p -m pytest -q tests -ra
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
```

The index builder resumes 256-document FiQA vector blocks. Optional arguments `0` and `1` prefill disjoint reverse shards with the same encoder. Build the final index once without a shard argument. Vector preparation seconds sum per-block timing and may exceed elapsed wall time with parallel preparation. CPU and CUDA share the same current Chroma generation. B1 recreates its own original-format Chroma and reference BM25 stores. Spot checks compare reused MiniLM vectors against the original embedding wrapper at absolute tolerance `2e-6`. Legacy pickle files are self-generated in scratch. Use only locally created indexes.

The QA experiment runs offline. SQuAD evidence is its labeled paragraph split into overlapping windows, Hotpot includes supplied distractors and FinQA presents its annotated financial record as rows and sections. The local ranker selects evidence before generation. Raw answers and citations stay under `.phase1/4c`. The benchmark reuses the production claim extractor for the deterministic comparison. It scores supplied annotations and explicit proxies. Recruitment claims should cite the JSON artifact and scope.

Use `python -m evaluation.audit_runtime` to refresh the dependency scan in local scratch if needed. Compare the preserved [OSV snapshot](../evaluation/reports/phase4c/security-osv.json). Runtime lock findings leave trusted uploads and private access as the operating boundary. Do not use benchmark data to adjust application settings. Record proposed follow-up changes in a separate phase.

## Remote verification ledger

Starting application commit was `59a2d290e5f366707c485d83fe77bd5e212dbfbb`. Each milestone push was verified by comparing the local commit with GitHub HEAD and `refs/heads/main`.

|Milestone|Verified commit|GitHub Actions|
|---|---|---|
|Configuration freeze|`8ad44ebd5867ca0af83541b2f65c217a7529c9a9`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52754075068)|
|Held-out cohort intake|`3e3fccb9381290d5ee4354baffd6e4bb6180f68a`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52755317904)|
|Grounded QA, provenance and OSV|`081bfdd5200e01c5dc31c328a2dd76a84a24d85e`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52757208407)|
|Malformed-output scoring and environment pin|`f83ffbcf2dd57fb9fc677a57fe547f0fa455ba7e`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52758444950)|
|Independent retrieval and serving|`add27ce54ab35db7ca084369bf06d09b206d3324`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52760272579)|

The closeout commit can be identified with `git log -1 --format=%H -- docs/PHASE_4C_HANDOFF.md`. Verify it against `git ls-remote origin HEAD refs/heads/main`. Its GitHub run covers the offline and Docker service jobs. For local reproduction, open the dashboard HTML in a browser from the same checkout as the supporting artifacts.
