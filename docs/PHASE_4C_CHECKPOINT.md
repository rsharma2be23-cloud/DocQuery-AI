# Phase 4C checkpoint

## Freeze

Verified local and remote starting HEAD at `59a2d290e5f366707c485d83fe77bd5e212dbfbb`. Preserved the untracked workspace drafts. Read the baseline, 4B, 4X and 4Y evidence and reviewed prior dataset scope and local artifacts. No final labels opened before the [protocol freeze](PHASE_4C_PROTOCOL.md).
Verified freeze push `8ad44ebd5867ca0af83541b2f65c217a7529c9a9` against GitHub. Opened the held sets after that verification.

Dataset intake complete. `python -m evaluation.phase4c.data` writes source and cohort fingerprints for SciFact 300, NFCorpus 323 and FiQA 648 queries. The strict within-domain sensitivity cohort is 286/318/648. `python -m evaluation.phase4c.qa_data` fingerprints 48 SQuAD 2.0 validation, 16 independent HotpotQA distractor-dev and 16 FinQA test cases. For HotpotQA, the original university host did not resolve. Used the pinned validation parquet from Hugging Face dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`. Official archive hashes are pinned in the loaders. Two focused metric tests and Ruff passed.
Dataset intake push verified at `3e3fccb9381290d5ee4354baffd6e4bb6180f68a`, [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52755317904).

QA evaluation complete. Eighty annotated questions were retrieved against locally built evidence indexes, then decoded with pinned Qwen 1.5B for retrieved and oracle inputs. Re-run scoring with `python -m evaluation.phase4c.qa_report`; generation is already cached. Raw exact match was 21/80 with 23/24 false answers on known negatives. Verification plus extraction fallback reached 23/80, with paired 95% CI spanning zero. A scoring check caught a sign/percent mismatch that generic word normalization incorrectly matched; FinQA primary exactness now uses the predeclared numeric check and both values are recorded. Zero of 16 FinQA cases matched the strict numeric rule. Seven focused tests passed. The provenance audit found nine synthetic project rows and zero human-reviewed project rows. OSV checked 111 pinned packages and flagged three.

## Next

Finish the existing FiQA vector preparation and index, then run its CPU, CUDA and original B1 ranker arms. Science and nutrition are already running or cached. Run the isolated HTTP and 16-query serial comparisons, final suite and report.
