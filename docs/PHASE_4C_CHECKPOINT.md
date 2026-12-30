# Phase 4C checkpoint

## Freeze

Verified local and remote starting HEAD at `59a2d290e5f366707c485d83fe77bd5e212dbfbb`. Preserved the untracked workspace drafts. Read the baseline, 4B, 4X and 4Y evidence and reviewed prior dataset scope and local artifacts. No final labels opened before the [protocol freeze](PHASE_4C_PROTOCOL.md).
Verified freeze push `8ad44ebd5867ca0af83541b2f65c217a7529c9a9` against GitHub. Opened the held sets after that verification.

Dataset intake complete. `python -m evaluation.phase4c.data` writes source and cohort fingerprints for SciFact 300, NFCorpus 323 and FiQA 648 queries. The strict within-domain sensitivity cohort is 286/318/648. `python -m evaluation.phase4c.qa_data` fingerprints 48 SQuAD 2.0 validation, 16 independent HotpotQA distractor-dev and 16 FinQA test cases. For HotpotQA, the original university host did not resolve. Used the pinned validation parquet from Hugging Face dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`. Official archive hashes are pinned in the loaders. Two focused metric tests and Ruff passed.
Dataset intake push verified at `3e3fccb9381290d5ee4354baffd6e4bb6180f68a`, [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52755317904).

QA evaluation complete. Eighty annotated questions were retrieved against locally built evidence indexes, then decoded with pinned Qwen 1.5B for retrieved and oracle inputs. Re-run scoring with `python -m evaluation.phase4c.qa_report`; generation is already cached. Raw exact match was 21/80 with 23/24 false answers on known negatives. Verification plus extraction fallback reached 23/80, with paired 95% CI spanning zero. A scoring check caught a sign/percent mismatch that generic word normalization incorrectly matched; FinQA primary exactness now uses the predeclared numeric check and both values are recorded. Zero of 16 FinQA cases matched the strict numeric rule. Seven focused tests passed. The provenance audit found nine synthetic project rows and zero human-reviewed project rows. OSV checked 111 pinned packages and flagged three.
QA and provenance push verified at `081bfdd5200e01c5dc31c328a2dd76a84a24d85e`, [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52757208407).

QA scoring audit complete. Three retrieved and two oracle decodes had malformed JSON. The first scorer credited one malformed negative in each arm as an abstention. Rescored the same cached generations with schema failures counted as errors. Final retrieved/oracle exact matches are 20/80 and 19/80, with zero valid abstentions in either. Fallback remains 23/80. Four focused tests passed. Added the runtime provenance file. A full suite before this scoring correction passed 184 tests. Rerun after the final validation changes.
Schema-audit push verified at `f83ffbcf2dd57fb9fc677a57fe547f0fa455ba7e`, [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52758444950).

Retrieval and serving complete. CPU and CUDA each completed 1,271 test queries with zero degraded responses. Original B1 completed the fixed 48-query subset. Pooled nDCG@10 was .4156 CPU and .4426 CUDA. Legacy/CPU/CUDA nDCG@10 on the matched slice was .4962/.4285/.5011. The prepared 57,638-passage FiQA index built in 75.36 s and occupies 642.32 MB. Serial runtime p95 was 3,015.81/459.14/63.58 ms. At four clients over the 10k fixture, CPU/CUDA successful throughput was 3.77/29.88 requests/s. Rejections at 16 clients were 24/32 and 23/32 respectively. Full regression passed 185 tests in 18.45 s, with two existing warnings. Five focused tests passed and Ruff passed. Existing raw outputs, source data and older reports were preserved.
Retrieval and serving push verified at `add27ce54ab35db7ca084369bf06d09b206d3324`, [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52760272579).

Published the [technical evaluation report](PHASE_4C_EVALUATION_REPORT.md), [benchmark dashboard](phase4c-dashboard.html), two SVG charts and the [engineering handoff](PHASE_4C_HANDOFF.md). Verified the report links, dashboards, counts and 15 JSON artifacts. The report includes nine ranked résumé candidates and lists opportunities reserved for another phase.

## Next

Phase 4C is complete. Verify this closeout SHA with `git log -1 --format=%H -- docs/PHASE_4C_HANDOFF.md` and `git ls-remote origin HEAD refs/heads/main`. The final push has its own CI run. Preserve the private caches and all scored data. No tuning or deployment work is pending in this phase.
