# Phase 4B · CI, observability and deployment verification

Use the [Phase 4A handoff](PHASE_4A_HANDOFF.md) for endpoints, authentication, indexing and recovery. This phase uses ₹0 in paid services. Models, credentials, production documents and persistent indexes stay outside Git.

## Measurements

The API smoke used three generated PDFs, FastEmbed 0.10.0, the existing MiniLM revision, BM25 and the L2 INT8 artifact. The cache was disabled. Three real extractive answers matched their expected evidence. A stopped-state backup was restored, and deletion was checked from the restored service. The 48 retrieval requests used FastAPI TestClient in one process, one workspace and twelve requests per level. These numbers compare overhead on this workstation. They do not measure proxy overhead, multi-workspace scaling or production capacity.

|Concurrency|p50 ms|p95 ms|QPS|Mean executor queue ms|Errors|Peak MiB|
|---:|---:|---:|---:|---:|---:|---:|
|1|43.91|47.64|22.57|.07|0|689.1|
|2|89.68|100.59|21.69|.10|0|689.4|
|4|175.02|190.82|21.90|.19|0|689.8|
|8|290.04|347.09|23.13|94.25|0|690.1|

The workspace reader lock serializes requests in the same workspace around snapshot use. The queue figure counts executor admission wait. It excludes time spent waiting for that lock. Throughput plateaued while p95 rose. Earlier measurements remain in the [initial API report](../evaluation/reports/phase4-api.json). The [instrumented report](../evaluation/reports/phase4-api-verified.json) records the model binaries, input fingerprint, Git base SHA, hardware and stage counts. Native provider response handling, quota and cooldown were tested with simulated transport. Live generation throughput was unmeasured.

The request logger emits a generated ID, operation, status and elapsed time. Prometheus text output records request counts, stage durations, candidate and token counts, executor queue time, provider calls and process RSS. Stage timings cover PDF parse and index builds, query embeddings, retrieval branches, fusion, reranking, cache events, correction, generation and citation verification where used. Stream status is recorded when headers are sent. Verification and provider timings cover the later work. The local SQLite MLflow run `edd83811ab14486aa338ba1928489f93` records the benchmark metrics and model metadata. Re-run with `python -m evaluation.track_api` using the project tracking environment.

## Dependencies and exposure boundary

OSV checked all 111 pinned runtime packages. FastEmbed 0.10.0 makes Pillow 13.0.0 compatible. Six MiniLM outputs at the same model revision differed by at most 2.24e-8 from the old runtime. The updated runtime passed the real PDF API smoke. Pillow's upgrade reduced the reported advisories. OSV still identified findings for ChromaDB 1.5.9, orjson 3.13.0 and Pillow 13.0.0. Those were the most recent PyPI versions available for the audit. Keep the deployment private and accept documents only from trusted users while those findings remain unresolved. The API uses embedded Chroma and does not start a public database server. Native parsing runs inside the service process, so it is not a security isolation boundary. [Runtime audit](../evaluation/reports/phase4-runtime-audit.json) · [Embedding compatibility](../evaluation/reports/phase4-runtime-compatibility.json)

Public deployment would also require TLS termination, credential rotation, endpoint rate limits at the ingress, protected volumes and parser isolation appropriate to hostile uploads. API storage is unencrypted at the application layer. The Compose example binds a loopback port. The Streamlit service is for local single-user use. No public service was launched.

## Container and CI

The Linux Docker image runs as UID 10001 with a pinned API dependency set, no Torch runtime, and offline models mounted read-only. The data volume stores SQLite and all indexed workspace state. The Compose file limits the service to two CPUs and 2 GiB, drops capabilities and uses a read-only filesystem with temporary scratch space. A private production-sized index or multiple simultaneous builds may need more resources. The measured compact workflow used about 690 MiB on Windows. A 2 GiB starting budget leaves room for the model, parsing and indexes. Validate actual corpus limits under Linux before selecting a host.

Generate workspace tokens and set DOCQUERY_TOKENS. Mount the Phase 2 model directory containing the `fastembed`, `hf`, `tokens` and `phase2` subdirectories. Model weights need read permissions for the non-root account. Start with `docker compose up --build`. Check `/health` for process liveness and `/ready` for model/storage availability. Use requirements-phase3.txt in a separate research environment if you need Torch, LightGBM or experimental models. These dependencies are unnecessary for the INT8 service. Docker Desktop's WSL client was present locally without a reachable daemon. GitHub Actions executed the Docker build and restart checks.

|Verified commit|Milestone|
|---|---|
|7c9b02be75d0df034c3ad5c3da9bd326c8717d83|Authenticated API, persistent jobs and native verification|
|dddff12e827c39d4a9c22f20393811190d9dca9b|Pinned service image and CI workflow|
|f0ae85994ea6cf3f3410f1342d63accb1393a50e|CI fixes, verification telemetry, quota and recovery coverage|
|323674dd445b373a463aed732c7cb57c2b59b111|Runtime upgrade and container document persistence check|

The [first workflow](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52524448110) built the image but failed the model-free test fixtures and a health connection reset during startup. The [replacement workflow](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52525111569) passed the 45-test offline suite and Docker build, health and volume restart checks. The [final implementation workflow](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52525994407) passed 46 offline tests, built the upgraded image and verified that an uploaded PDF persisted across container restart. The offline tokenizer fixture and provider double are explicit and the actual CPU model smoke runs separately. The CI gate tests deterministic relevance, citation completeness, workspace isolation, cache behavior and job rollback. It does not use shared-runner latency as a gate.

## Verify locally

Use the [Phase 2 environment variables](PHASE_2_HANDOFF.md), then use the following commands. The final regression used the updated FastEmbed and Pillow packages over the existing Windows model environment. The lock can be regenerated for Linux by filtering the two FastEmbed and Pillow lines from requirements-dev.txt into .phase1/api-constraints.txt and following the command at the top of requirements-api.txt.

```powershell
$env:RAG_RANKER = "L2-int8"
$env:RAG_CACHE = "off"
& $p -m evaluation.api_smoke
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
& $p -m pytest -q tests
```

Final local regression passed 160 tests, with zero failures and skips. The run reported existing Chroma and AnyIO deprecations. An earlier full run exposed a snapshot test double that needed the parser cancellation callback. The fixture was updated and the suite rerun. Frozen evaluation sets were retained. Comprehensive benchmarks remain for Phase 4C.
