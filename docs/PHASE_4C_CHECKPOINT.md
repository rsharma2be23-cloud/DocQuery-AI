# Phase 4C checkpoint

## Freeze

Verified local and remote starting HEAD at `59a2d290e5f366707c485d83fe77bd5e212dbfbb`. Preserved the untracked workspace drafts. Read the baseline, 4B, 4X and 4Y evidence and reviewed prior dataset scope and local artifacts. No final labels opened before the [protocol freeze](PHASE_4C_PROTOCOL.md).
Verified freeze push `8ad44ebd5867ca0af83541b2f65c217a7529c9a9` against GitHub. Opened the held sets after that verification.

Dataset intake complete. `python -m evaluation.phase4c.data` writes source and cohort fingerprints for SciFact 300, NFCorpus 323 and FiQA 648 queries. The strict within-domain sensitivity cohort is 286/318/648. `python -m evaluation.phase4c.qa_data` fingerprints 48 SQuAD 2.0 validation, 16 independent HotpotQA distractor-dev and 16 FinQA test cases. For HotpotQA, the original university host did not resolve. Used the pinned validation parquet from Hugging Face dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`. Official archive hashes are pinned in the loaders. Two focused metric tests and Ruff passed.

## Next

Continue the already started FiQA full index and QA decode checkpoints under `.phase1/4c`. CPU science and nutrition are recorded locally. Run CUDA and legacy against the matched cohorts, then report and benchmark in isolated processes.
