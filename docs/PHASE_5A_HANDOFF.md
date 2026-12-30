# Phase 5A engineering handoff

[Engineering report](PHASE_5A_ENGINEERING_REPORT.md) · [Checkpoint](PHASE_5A_CHECKPOINT.md) · [JSON evidence](../evaluation/reports/phase5a/) · [Monitoring example](phase5a-ops-example.html)

## Service architecture and operator access

```mermaid
flowchart LR
    C[Private HTTP client] --> A[FastAPI authentication and admission]
    A --> X[Bounded request executor]
    X --> S[Workspace generation lease]
    S --> R[Dense and lexical search]
    R --> F[Fusion and reranking]
    F --> E[Evidence selection and verification]
    E --> C
    X --> J[Bounded indexing jobs]
    J --> P[Local PDF parse and embedding]
    P --> W[Atomic SQLite generation publication]
    W --> S
```

```mermaid
flowchart LR
    R[Generated request ID] --> C[Request context]
    C --> W[Request and branch workers]
    C --> I[Index job]
    W --> B[Bounded stage recorder]
    I --> B
    B --> M[Operator Prometheus scrape]
    B --> J[Operator JSON snapshot]
    J --> D[Offline monitoring dashboard]
    Q[Versioned release fixtures] --> G[CI quality gate and SQLite MLflow]
```

For multi-workspace instances, set `DOCQUERY_METRICS_WORKSPACE` to the dedicated authorized operator workspace. Both `/metrics` and `/v1/ops/telemetry` use the existing bearer authorization and workspace quota. Keep operator credentials and exports local. The snapshot contains process aggregates, stage labels and server-generated correlation IDs. The 192-event ring is volatile. Counters reset on restart. Bucket bounds are estimates, and HTTP header latency is separate from streaming terminal events. Dashboard values show averages since startup. Prometheus can compute interval rates from counter differences.

Use a private environment variable for the bearer credential. With the Phase 4Y CPU environment active, for example:

```powershell
$operatorHeaders = @{Authorization = "Bearer " + $env:DOCQUERY_OPERATOR_TOKEN}
Invoke-WebRequest http://127.0.0.1:8000/v1/ops/telemetry -Headers $operatorHeaders -OutFile .phase1/5a/telemetry.json
& $p -m evaluation.phase5a.dashboard .phase1/5a/telemetry.json .phase1/5a/dashboard.html
```

Open the HTML locally. In Prometheus, use `rate(docquery_requests_total[5m])` and `histogram_quantile(0.95, sum by (le, stage) (rate(docquery_stage_latency_seconds_bucket[5m])))`. Inspect stage event counts for rejection, timeout, cancellation, abstention and citation failures. Use process CPU seconds and RSS for host telemetry. CUDA allocator gauges are available after CUDA initializes. Host GPU utilization sampling belongs in local GPU tooling.

## Reproduction

Keep the [Phase 4Y environment and pinned assets](PHASE_4Y_HANDOFF.md). Use the verified development fixtures and private Phase 4Y 1k/10k HTTP generations. No final judgments are needed. Preserve old results. Use a disposable checkout for publishing another report. Set `RAG_RANKER=L2-int8` and `RAG_CACHE=off` before local experiments.

```powershell
& $p -m evaluation.phase5a.observability
& $p -m evaluation.phase5a.gate --publish
& $p -m evaluation.phase5a.recovery
& $p -m evaluation.phase5a.security
& $p -m evaluation.phase5a.public_safety
& $p -m evaluation.phase5a.load
& $p -m evaluation.phase5a.load --rate 1
$cpuPath = $env:PYTHONPATH
$env:PYTHONPATH = "$PWD/.phase1/4y/cuda;$cpuPath"
$env:RAG_RANKER = "L4-cuda"
& $p -m evaluation.phase5a.load
& $p -m evaluation.phase5a.load --rate 2
$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
& $p -m pytest -q tests -ra
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
```

The offline release gate logs to the existing local SQLite MLflow database when run with `--track` and the prepared tracking overlay. See the 4Y handoff for how to load it. For matched measurements, run `python -m evaluation.phase5a.gate --compare-load BASELINE.json CANDIDATE.json`. The gate rejects a worse success count or p95 above its tolerance. Run on the same hardware and profile. The public answerability stress check uses the cached SQuAD 2.0 **training** archive pinned in the Phase 4C handoff. OSV checks send package names and pinned versions to the public advisory endpoint. The preserved package outputs contain no private data.

## Operator decisions and recovery

- Keep the validated CPU model as champion and CUDA as an opt-in profile. Before promoting a change, record dataset, application, lock, model and retrieval configuration fingerprints. Require deterministic CI gates and compare matched neural development quality, citation safety, successful throughput and latency. Require zero new incorrect citations and no increase in errors or queue rejections. The local latency allowance is baseline p95 × 1.25 + 10 ms under a matched deployment profile. Archive the challenger and champion artifacts and approve explicitly.
- Roll back by restoring the last verified revision and runtime profile, then restart. For an optional GPU initialization problem, inspect fallback metrics and return to `RAG_RANKER=L2-int8` if necessary. Check `/ready` and confirm the expected engine before repeating a performance claim.
- A 429 indicates that the executor or workspace limit is protecting the service. Reduce offered traffic and inspect the request rejection counters. Avoid replaying a timed-out mutation or hosted generation. Poll an existing job with bounded intervals.
- A failed index leaves the previous successful generation live. Check the job state and logs. Rebuild from retained workspace uploads after fixing the dependency. A timed-out HTTP request signals queued and cooperative stages. Native work can retain its slot until it returns.
- For backup, stop the single owner and copy the complete data volume, including SQLite and indexes. Restore to a new private volume, verify readiness, compare evidence records and verify deletion before switching storage. A copy of a running volume does not provide that consistency guarantee.
- Deploy privately on loopback with authentication, trusted PDFs, a non-root account and resource limits. Keep the [4B restrictions](PHASE_4B_HANDOFF.md). The container CI uses fixture vectors and rank scores. Test actual cached models under the target container resources before promoting a model-backed deployment.

## Verified milestones

Each milestone SHA was checked against GitHub HEAD and main immediately after push.

|Work|Commit|Workflow|
|---|---|---|
|Bounded observability|`1336c12`|[Superseded](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52800656336)|
|MLOps fixture gates|`2fe5dc3`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52800793085)|
|Cancellation and recovery|`050f139`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52801381046)|
|Evidence and upload safeguards|`8fc1734`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52801607117)|
|Expanded Docker lifecycle|`f79845d`|[Found missing SciPy](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52801977389)|
|Sparse runtime fix|`11e6189`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52802460972)|
|Final benchmarks and checks|`d6491eb`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52803844595)|

Find the closeout SHA with `git log -1 --format=%H -- docs/PHASE_5A_HANDOFF.md` and independently check it with `git ls-remote origin HEAD refs/heads/main`. Use GitHub Actions for both the offline and container job results.
