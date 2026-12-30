# Phase 5A checkpoint

Phase 4C closeout verified at `51920aa5c9cbb32f621b6879019c568c5a554564` on GitHub main. [Phase 4C CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52760719166). Preserve historical reports, frozen judgments, the production CPU and optional CUDA profiles, unrelated local drafts and the private deployment boundary. Budget ₹0.

## Plan

Extend the existing private Prometheus endpoint and correlation through worker contexts. Measure its cost. Reuse local evaluation and MLflow for versioned gates. Exercise failure containment, scoped authorization and evidence integrity with local fixtures. Run sustained plus burst workloads, verify container lifecycle through GitHub Actions when local Docker is unavailable, and publish a handoff.
## Observability

Recovered existing working changes and completed the focused suite (16 passed). Histograms and the private telemetry endpoint preserve request correlation through worker contexts, with 192 trace events and allowlisted stage names. Eight emitters recorded 480 test events without loss. Paired loopback benchmark measured 96 requests per arm on the 1k fixture. All responses matched, and both arms had zero failures. Observed median trial p95 was about 347 ms with telemetry on and off. Individual trials varied. Run `python -m evaluation.phase5a.observability`. Render an operator JSON export with `python -m evaluation.phase5a.dashboard INPUT OUTPUT`.

## Next

Continue the deterministic MLOps gate and local MLflow record. Then complete cancellation and fault probes, defensive security checks, sustained serving and CI container smoke.
