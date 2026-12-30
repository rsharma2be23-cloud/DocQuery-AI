# Phase 5A checkpoint

Phase 4C closeout verified at `51920aa5c9cbb32f621b6879019c568c5a554564` on GitHub main. [Phase 4C CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52760719166). Preserve historical reports, frozen judgments, the production CPU and optional CUDA profiles, unrelated local drafts and the private deployment boundary. Budget ₹0.

## Plan

Extend the existing private Prometheus endpoint and correlation through worker contexts. Measure its cost. Reuse local evaluation and MLflow for versioned gates. Exercise failure containment, scoped authorization and evidence integrity with local fixtures. Run sustained plus burst workloads, verify container lifecycle through GitHub Actions when local Docker is unavailable, and publish a handoff.
## Observability

Recovered existing working changes and completed the focused suite (16 passed). Histograms and the private telemetry endpoint preserve request correlation through worker contexts, with 192 trace events and allowlisted stage names. Eight emitters recorded 480 test events without loss. Paired loopback benchmark measured 96 requests per arm on the 1k fixture. All responses matched, and both arms had zero failures. Observed median trial p95 was about 347 ms with telemetry on and off. Individual trials varied. Run `python -m evaluation.phase5a.observability`. Render an operator JSON export with `python -m evaluation.phase5a.dashboard INPUT OUTPUT`.
Observability push verified at `1336c12d929c1ee70ec51c7dadf41a7b71d35ee6`.

## Evaluation and MLOps

Development-only gate exercises real fusion and citation checking against fixed branch fixtures. Champion MRR@10 and verification were 1.0. Deliberate challenger scored 0.5 and 0.0 and was rejected on both. CI runs the deterministic tests. Local latency threshold arithmetic was tested on labeled synthetic values. Dataset, lock, retrieval options, verification code and available model artifacts are fingerprinted. Two local SQLite MLflow run IDs are in the report. Reproduce with `python -m evaluation.phase5a.gate --publish --track` using the prepared MLflow overlay. Six focused tests passed.
Gate push verified at `2fe5dc38a0c66b12d6045f54cecd33922255a294`.

## Reliability

Request deadlines signal running cooperative stages while retaining executor and snapshot leases until native work drains. Answer endpoints fail closed when retrieval reports branch or ranker degradation. Hosted failures use capped exponential cooldown without replaying a billable request. Seventeen focused tests passed. `python -m evaluation.phase5a.recovery` recovered all five local faults and lifecycle operations with exact answer payload checks. The first probe polled too quickly for the existing rate limit. Slower polling passed without changing quotas. See `evaluation/reports/phase5a/recovery.json`.

## Next

Finish the defensive security milestone. OSV and PyPI artifacts are available locally. Then run paced CPU and CUDA loads and the expanded container workflow.
