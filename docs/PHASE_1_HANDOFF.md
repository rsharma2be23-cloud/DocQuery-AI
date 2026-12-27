# Phase 1 handoff

**Ready for controlled Phase 2 retrieval experiments.** The evidence supports trying selective reranking, measuring more queries and building reviewed labels. It does not establish production readiness, improved accuracy, faster hybrid retrieval or a completed 1,000-question benchmark.

## How to resume

Use [the engineering log](ENGINEERING_PROGRESS.md) for the Windows setup, development freeze, public archive hashes and original worktree. Use [the benchmark report](../BASELINE_REPORT.md) for commands, hardware, sampling and stage measurements. Keep .phase1 private. The archive files, original worktree, isolated Python environments, downloaded weights, test scratch and indexes are intentionally outside Git. The existing .venv and live collection were preserved.

From the root after setting the log's environment variables, with the tokenizer and both models cached:

```powershell
$env:PYTEST_ADDOPTS="--basetemp=.phase1/pytest-$([guid]::NewGuid())"
$env:HF_HUB_OFFLINE="1"
& $p -m pytest -q tests
& $p -m evaluation.runners.smoke
& $p -m evaluation score evaluation/configs/example.jsonl
& $p -m evaluation prepare evaluation/configs/fixture.jsonl .phase1/fixture --version 1
```

Each pytest invocation needs a new scratch path. Use a separate environment with requirements-tracking.txt for optional local SQLite recording via the score command with --track. No hosted keys are needed. Make sure provider variables are absent for offline application runs. Disabling dotenv alone does not clear inherited credentials.

## What changed

- Streamlit now delegates to backend/services/ingest.py. The build returns a complete snapshot. The prior state survives failed processing. Context-local paths in scope.py separate Chroma, JSON BM25, images and caches. This boundary depends on the caller entering generation(). Direct service calls without it retain the old default paths. There is no tenant authentication. Old generations are retained on disk.
- File bytes drive document identity. The first upload name wins for identical files. Text numbering starts at zero per document. Page numbers start at one. Spans, when available, are half-open offsets into normalized page text. Section names require upstream section metadata. Raw PyMuPDF annotation offsets can differ from normalized chunks. Repeated text can make span alignment ambiguous.
- Search keeps raw Chroma distance, deterministically breaks RRF ties and reports degraded service. Comparison backfills absent document IDs using filtered dense search. It can exceed the usual five passages. Retrieval coverage cannot guarantee claim support. Extraction cache keys include question and ordered evidence. Schema, validation feedback and comparison names are prompt values. Partial summaries warn and bypass cache writes.
- The evaluation CLI supports score, prepare, benchmark, scale and report. [Metric and review instructions](../evaluation/reports/REVIEW.md) distinguish deterministic measures from reviewer judgments. The project uses BEIR archive formats directly and checks ranking metrics with ir_measures. No RAGAS judge, paid API, cloud tracking or external inference was used.

## Verification and open work

The original suite passed 78 tests with three warnings. The updated suite passed 91. The separate offline smoke test verified real PyMuPDF parsing, token splitting, vector search, lexical persistence, neural reranking and two session snapshots. Browser upload events, real provider output and deployed concurrency remain unverified. No GitHub workflow is tracked. All implementation milestones were pushed directly to main and checked against remote HEAD.

| Verified push | Scope |
|---|---|
| 0a50de3 | Isolated baseline and test dependencies |
| 2b0387d | Prompt and cache correctness |
| 138ebc8 | Snapshot ingestion, identity, JSON lexical storage, comparison and failure handling |
| dae6aa2 | Metrics, scoring CLI, pinned CPU environment |
| cd6f27a | Adapters, release checks and synthetic examples |
| c2a8106 | Verified local MLflow metric names |
| 8dd0e77 | Paired retrieval, scaling runner and sanitized reports |
| e5c79fe | Real offline PDF smoke verification |

1. Prioritize reranker cost. B2 spent 2425 ms of its 2439 ms mean retrieval time in the cross-encoder. Repeat on larger development subsets with paired per-query quality deltas before selecting a candidate cap. The measured B2 and original hybrid nDCG@5 were both .8924. B0 reached .9375 on the small subset.
2. Curate the project benchmark. The nine synthetic validation rows are infrastructure examples. No project questions have human approval. The 809 SciFact train and 324 NFCorpus dev queries belong to external tasks. Only eight SciFact queries were timed. All external test judgments remain untouched. Validate the other adapters against approved real datasets. Review split leakage beyond exact document keys and token overlap. Protect final releases with independently stored hashes and restricted write access.
3. Add a local text generator and review outputs before making claims about faithfulness, citations, numerical accuracy, summaries or abstention. Current generation timing support is a callback tested with a stand-in. No generation benchmark was run. No explicit timeout policy was tested. The benchmark fails fast and resumes completed variants only.
4. Extend the synthetic lexical scaling series to real, long, multimodal chunks and full vector indexes with process memory limits. Add background ingestion, retention, permission checks, concurrency tests and CI before shared deployment. Review licensing and existing tracked sample assets before distribution.
