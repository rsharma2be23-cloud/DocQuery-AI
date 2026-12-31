# Phase 6 handoff

[Final engineering report](FINAL_ENGINEERING_REPORT.md) · [Benchmark dashboard](phase6-benchmarks.html) · [Architecture](ARCHITECTURE.md) · [Local demo](DEMO.md) · [Checkpoint](PHASE_6_CHECKPOINT.md)

## Use and boundaries

Use the CPU setup in the [README](../README.md#local-cpu-quickstart) for the private API and local demonstration. Its embedded Chroma, MiniLM encoder, BM25S and L2 INT8 reranker use cached public assets. Opt into L4 CUDA and generation-scoped lexical residency only with the documented host and environment. Keep decoder and trained reader experiments outside the API. [Runtime profiles](PHASE_5B_HANDOFF.md#runtime-profiles)

The [Streamlit walkthrough](DEMO.md#walk-through-the-browser) uses synthetic PDFs and no hosted providers. The dedicated Linux UI lock keeps Streamlit’s Pillow constraint separate from the API image. Session state holds the conversation and selected snapshot. Closing the session may discard that conversation. Use the authenticated API for persistent workspace state, deletion, streaming and monitoring. The real model container exercises extraction after reranking. Hosted answer and vision calls were excluded from verification to keep the demo local and free.

Maintain the private deployment boundary. Nine CVEs remain in the Python lock. Bursts still reject requests, and the default guard still answers many questions with insufficient evidence. Consult the [risk register](PHASE_5B_SECURITY.md) and [operator procedures](PHASE_5A_HANDOFF.md#operator-decisions-and-recovery). No public deployment was performed.

## Reproduce verification

- Run `python -m evaluation.phase6.demo` in the CPU environment with pinned local assets. Add `--samples .phase1/6/sample` for browser fixtures.
- Use the browser instructions in [DEMO.md](DEMO.md#walk-through-the-browser) to reproduce the captures. The harness tests a desktop viewport and 390-pixel mobile viewport.
- Run `python -m evaluation.phase6.benchmarks` in a Git checkout with the archived artifacts intact. This rebuilds the dashboard and machine-readable ledger without model inference.
- Run `python -m pytest -q tests -ra` in the prepared local model environment with the dependencies from `requirements-dev.txt`. Use the cached 4Y settings and optional overlays described in the [4Y handoff](PHASE_4Y_HANDOFF.md#reproduction-environment). Use `python -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation` for the matching lint pass.
- Run the Python lock advisory check through `python -m evaluation.phase5b.audit` in a disposable checkout. It writes an audit result and queries OSV and PyPI with public package data. Keep the original Phase 5B measurement intact. [Phase 6 receipt](../evaluation/reports/phase6/security-review.json)
- Use the [5B handoff](PHASE_5B_HANDOFF.md#reproduce-the-evidence) for Docker checks, CUDA load comparisons and experimental answerability. Keep any output archives and temporary generations outside Git.

## Publication ledger

Each SHA was independently checked using the remote heads after push. A superseded workflow may be cancelled by the repository's concurrency rule. Use the closeout run for the final CI result.

|Milestone|Verified commit|Workflow|
|---|---|---|
|Functional workflows and real-model demo|`7d282dd`|[Passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52915036134)|
|Streamlit usability and browser screenshots|`f628592`|[Superseded](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52915597901)|
|Dashboard and archived evidence|`86e50b2`|[Superseded](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52915696425)|
|Metrics and dependency review|`ae3e009`|[Superseded](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52915924325)|
|README and demo guide|`335ec05`|[Superseded](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52916034298)|
|Résumé and technical interview guide|`a39cc1f`|[Workflow](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52916221664)|
|Initial closeout and frontend CI coverage|`dabc7c5`|[Found a dependency conflict](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52916484778)|
|Isolated UI lock|`70da737`|[Found an undeclared adapter import](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52916960909)|

The closeout SHA is `git log -1 --format=%H -- docs/PHASE_6_HANDOFF.md`. Both `HEAD` and `refs/heads/main` from `git ls-remote origin HEAD refs/heads/main` should match at closeout. The associated Regression run must pass the offline and container jobs.

Historical source measurements, frozen holdouts and unrelated local changes were preserved. [Résumé metrics](RESUME_METRICS.md) · [Technical interview guide](TECHNICAL_INTERVIEW_GUIDE.md)
