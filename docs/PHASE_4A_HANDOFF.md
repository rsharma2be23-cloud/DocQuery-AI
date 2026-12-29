# Phase 4A · Authenticated document API

DocQuery-AI now runs as a FastAPI service with offline indexing, retrieval, verified evidence previews and table calculations. Streamlit retains its local single-user workflow and calls the shared parsing, retrieval and evidence services. Its sidebar asks for consent before sending passages to Groq or images to OpenAI. Extractive previews remain usable without either provider.

## API

All data routes require a bearer token. The server derives the workspace from the credential mapped in DOCQUERY_TOKENS. Each credential should be an independently generated random token. The service uses one process per data root and a filesystem ownership lock.

|Method and path|Behavior|
|---|---|
|GET /health, GET /ready|Process liveness and storage plus embedding and reranker initialization|
|POST /v1/documents|Raw application/pdf with X-Filename. Stores validated source bytes and returns a SHA-256 document ID|
|GET /v1/documents|Lists source documents for the authenticated workspace|
|POST /v1/index|Queues a full snapshot build over the current source set|
|GET /v1/jobs/{id}, DELETE /v1/jobs/{id}|Reads indexing state or requests cancellation|
|DELETE /v1/documents/{id}|Queues removal and rebuild of retained documents|
|POST /v1/retrieve, POST /v1/answer|Hybrid passages or verified evidence preview|
|POST /v1/compare, POST /v1/summarize|Scoped comparison or cited extractive summary|
|POST /v1/extract, POST /v1/table|Verified numeric mentions and citations, or deterministic table calculations|
|GET /v1/evidence/{id}|Reads a source from the current workspace generation|
|POST /v1/answer/stream|SSE processing event followed by a final or error event|
|GET /metrics|Prometheus-compatible service metrics. In a multi-workspace instance, designate the metrics workspace explicitly|

Query bodies include `query`, an optional `documents` list of up to five document IDs and a `limit` from one to ten. Unknown IDs in another workspace receive the same error as absent IDs. Document selection uses per-document lookup. `summary` requests checked lead sentences. Topic prompts use retrieval. Offline extraction reports numeric mentions and matched units with their evidence IDs. Table requests use the grammar in the [Phase 3E handoff](PHASE_3E_HANDOFF.md). Errors use a stable code and server-generated request ID. Retrieval infrastructure failures return an error or degraded status, depending on which evidence remains available.

Production retrieval uses the validated dense and sparse branches, equal RRF and L2 INT8 reranker with pre-provisioned artifacts. Corrective retrieval and calibrated sufficiency retain their explicit experimental flags. Set DOCQUERY_GROQ to on and configure a key to allow hosted generation. Each hosted request also requires `external: true` and `consent: true`. The operator enables this path and discloses that selected passages and the question go to Groq. The service buffers native Groq stream fragments, checks full source sentences, and emits an answer only after verification. SSE clients receive progress while the operation runs. A provider quota error opens a 60-second cooldown. The process allows one concurrent provider call and twelve calls by default. Tests used a transport double. Live provider quality and allowances were outside this run.

## Persistence and recovery

Source PDFs and job state live in SQLite. Private build directories hold dense and sparse indexes, evidence metadata, figures and caches. Readers use the latest committed generation. A rebuild acquires the workspace publication lock only at commit. Cancellation and expired deadlines are rechecked there. Failed builds leave the previous generation usable. On restart, unfinished builds move to failed with an interrupted error and orphan generations are cleaned. Timeout responses discard late request results. Native operations may occupy a bounded worker until they return. Index stages checkpoint between pages and before publication.

Default API limits are 16 MiB per upload, 100 pages and 20 documents per workspace. The service rejects oversized pages and encrypted or unreadable PDFs. Small JSON requests have a separate 16 KiB body limit. Four request workers and one indexing worker share bounded queues. Query execution defaults to 15 seconds, indexing to 180 seconds. Quotas and limits constrain inputs but do not turn the native parser into a sandbox. Serialize parser calls within the process. API vision is disabled. An explicit Streamlit checkbox covers that separate local path.

Once deletion succeeds, the source is removed, the current pointer references a clean snapshot, retired generations are purged and associated caches are evicted. A cleanup error is recorded in the job and startup retries orphan cleanup. SQLite secure-delete is enabled. Storage snapshots, filesystem recovery, backups and overwritten volume blocks are outside application-level erasure. Restrict and expire those separately.

For a consistent backup, stop the single service, copy the complete DOCQUERY_DATA directory to an access-restricted destination, and exclude the transient owner lock file. Stop the service before restoring into an empty data root. Keep model artifacts separately. Use the same bearer credential mapping when restoring. The real smoke copied stopped state, reopened it in a second instance, read a cited answer and verified deletion and old-generation removal.

## Local start and reproduction

Load the CPU model cache variables from the [Phase 2 handoff](PHASE_2_HANDOFF.md) and the offline RAG_RANKER setting below. Install the Linux API lock for the container or use the existing project environment on Windows. The API is separate from the Streamlit single-user app.

```powershell
$env:DOCQUERY_TOKENS = & $p -c 'import json,secrets; print(json.dumps(dict(local=secrets.token_urlsafe(36))))'
$env:HF_HUB_OFFLINE = "1"
$env:RAG_RANKER = "L2-int8"
& $p -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Use the generated value for the `local` bearer token from your process environment. Create a source with application/pdf and X-Filename, call POST /v1/index, poll the job, then POST a question. The [real scripted smoke and benchmark](../evaluation/api_smoke.py) exercises the API with production CPU inference. It uses FastAPI TestClient HTTP semantics and generated PDFs. It excludes proxy and network overhead.

The initial implementation was pushed and verified at `7c9b02be75d0df034c3ad5c3da9bd326c8717d83`. See the [Phase 4B handoff](PHASE_4B_HANDOFF.md) for final test counts, deployment boundaries and CI.
