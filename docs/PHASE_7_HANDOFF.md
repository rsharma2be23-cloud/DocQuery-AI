# Phase 7 handoff

[Research report](PHASE_7_RETRIEVAL_RESEARCH_REPORT.md) · [Results and charts](PHASE_7_RESULTS.md) · [Matrix](PHASE_7_RESEARCH_MATRIX.md) · [Reproduction](PHASE_7_REPRODUCTION.md) · [Checkpoint](PHASE_7_CHECKPOINT.md) · [Résumé evidence](RESUME_METRICS.md)

## Operational decision

Keep the existing authenticated service on the validated CPU defaults or existing optional fast L4 path. For local retrieval on trusted PDFs, start with **balanced**. It uses one exact Granite index and achieved .3964 nDCG@10 at 42.9 ms warm p95 on 200 public confirmation queries. **Maximum** passed the independent comparison against fast L4, scoring .4026 at 157.8 ms. Its additional gain over balanced was statistically inconclusive. The 1,271-query historical comparison reached .5228 versus .4426. The .60 pooled stretch objective remains open.

### Use the optional profiles

Use the environment block in the [reproduction guide](PHASE_7_REPRODUCTION.md), with the isolated CUDA overlay, cached 4Y L4 and the existing tokenizer cache. In a complete repository checkout run the following from the root. Only fetch the pinned Granite assets if missing. The application checks the published promotion receipt. Enter the question at the local prompt. The JSON output includes evidence and page metadata and should remain private.

```powershell
& $p -m evaluation.phase7.assets granite
& $p -m backend.quality --profile balanced --limit 5 .\trusted.pdf
& $p -m backend.quality --profile maximum --limit 5 .\trusted.pdf
```

The command is retrieval-only. It rebuilds a temporary snapshot for a single query, so setup can dominate wall time. The public timings use prepared indexes. No account or hosted API is needed. Both profiles require a working local GPU environment. If assets, memory or GPU support are missing, return to the existing CPU application and remove the CUDA overlay. No migration or rollback of stored workspaces is needed. There is no silent fallback or hosted generation. The local profiles do not replace the answer pipeline.

**Keep the service private.** The earlier dependency advisories, semantic answer limitations and burst rejections still apply. Use trusted files, loopback and authenticated workspaces. The optional CLI has no hosted endpoint. Its timer covers ranking between model calls, with no preemption of a native kernel. The 4,096-chunk local limit, PDF parser and single-query path are outside the public whole-document benchmark.

## Evidence and verification

* [Public confirmation](../evaluation/reports/phase7/confirmation.json) includes five distinct arms and one identical alias. Each arm used the same 100 queries in each full corpus. [Paired ablations](../evaluation/reports/phase7/ablation.json) and [overlap audit](../evaluation/reports/phase7/audit.json) cover the duplicate and self-match rules.
* [Historical results](../evaluation/reports/phase7/historical.json) compare the disclosed three-domain cohort with the original archived CPU and L4 arms. Keep this separate from confirmation. The public tasks are now disclosed as well. Any future optimization needs a fresh evaluation reservation.
* [Training curves](../evaluation/reports/phase7/train-hard.json), [calibration](../evaluation/reports/phase7/calibration.json) and the [development ledger](../evaluation/reports/phase7/development.json) cover rejected variants. Neither trained adapter nor generated query text is required by the frozen profiles.
* [Verification](../evaluation/reports/phase7/verification.json) records 218 local passes, two deprecation warnings and a real CPU API demo. [GPU smoke](../evaluation/reports/phase7/pdf-integration.json) found the correct page with both profiles, two distinct synthetic PDFs and a duplicate input. The full CI workflow includes offline, Streamlit and real-model container checks. It does not replicate the local GPU benchmarks.

Use the CPU overlay for the default regression suite, then switch to the isolated CUDA overlay for the private PDF check.

```powershell
$env:PYTHONPATH = $cpuPath
$env:RAG_RANKER = "L2-int8"
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
& $p -m pytest -q tests -ra
& $p -m evaluation.phase6.demo
$env:PYTHONPATH = "$PWD/.phase1/4y/cuda;$cpuPath"
$env:RAG_RANKER = "L4-cuda"
& $p -m evaluation.phase7.integration
```

The benchmark, training and application checks used local hardware and existing free CI. Paid spend was ₹0. No weights, generated indexes, user text or credentials belong in the repository.
