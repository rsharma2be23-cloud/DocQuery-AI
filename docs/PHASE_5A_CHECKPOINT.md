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
Reliability push verified at `050f13971e9a85dbaf209fe9ddc4ea681b422e9b`.

## Security

Reject ambiguous citation lookups and early oversized declared bodies while keeping streamed byte limits. Fixed evidence-integrity probe rejected seven invalid cases and accepted two legitimate controls, with the ambiguous API lookup rejected separately. Existing authentication, upload and citation safety tests ran with the new cases. Twenty-eight focused tests passed. OSV rechecked 111 runtime packages. The three affected pins were still the latest PyPI versions at the check, so no compatible upgrades were selected. `python -m evaluation.phase5a.security` reproduces the sample. Keep private service and trusted uploads.
Security push verified at `8fc17345bb6862fb06c7537130e2aec617d7510d`.

## Container verification

Expanded the GitHub container smoke to full PDF ingestion, ranking, checked extraction, restart, evidence and deletion under non-root Compose-equivalent restrictions. The fixture encoder/ranker lives outside the runtime image and verifies the real persistence, parser and answer path. Syntax and format checks passed. The GitHub run supplies Docker evidence because local Docker is unavailable. It publishes container size and startup timings.
Container smoke push at `f79845d676925f78c85b85696890530ae8754acf` was verified. Its CI built and started the image, then failed during indexing. The minimal runtime lock omitted SciPy even though BM25S construction imports `scipy.sparse`. Added the already locally validated SciPy 1.18.1 version and included sparse regression in CI. Focused sparse and reliability tests passed. Indexing logs record only exception types.
Runtime fix push verified at `11e6189e842f4462b65a2b07636082a23b3ee77d`. [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52802460972). Container fixture verified seven lifecycle checks. Image size 264.7 MB, cold health 5.75 s, restart health 1.93 s. Real models were exercised in the local probes, with fixture models in Docker.

## Load and final local tests

At the matched 2 offered/s pace over four workspaces, CPU served 124/130 and CUDA served 130/130. Successful p95 was 4,216 and 2,558 ms. CPU served 65/65 at 1/s (948 ms p95). CUDA served 211/390 at 6/s and the mixed update returned an HTTP error. All outcomes and burst 429s are recorded. Local full suite passed 195 tests with two pre-existing warnings, plus Ruff. OSV rechecked 112 final runtime pins and found the same three affected packages. The public SQuAD 2.0 training sample exposed 9/16 false answers on known negatives. Final gate runs with the corrected lock are recorded in SQLite MLflow.
Benchmark push verified at `d6491eb5cf69271e45978f63928e457c85a7081a`. [Both GitHub jobs passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52803844595).

Published the [engineering report](PHASE_5A_ENGINEERING_REPORT.md), seven résumé candidates, [handoff](PHASE_5A_HANDOFF.md), two architecture diagrams and a [sanitized operations example](phase5a-ops-example.html). Verified links, all 15 JSON artifacts and the HTML. The report distinguishes short local trials, fixture-model Docker validation, unmeasured production behavior and unresolved security advisories.

## Next

Phase 5A is complete. Verify the closeout with `git log -1 --format=%H -- docs/PHASE_5A_HANDOFF.md` and `git ls-remote origin HEAD refs/heads/main`. Check the closeout workflow. Preserve the private deployment boundary and leave Phase 5B pending.
