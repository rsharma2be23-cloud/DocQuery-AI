# Phase 4X development protocol

Base `3176d8a55c08c59eae83d1f131de6000e9cbe166`. Keep Phase 4C closed. Use the grouped Phase 3 SciFact fit and validation split for learning and selection. Previously observed SciFact held and NFCorpus dev can expose regressions. Retain all empty results. Compare identical candidate pools and separate scoring time from end-to-end service latency.

Reserve the first 64 unique FiQA dev queries in ascending SHA-256 order of ID, after excluding normalized duplicates of previous queries. Use all dev positives plus 4,096 other documents ordered by hashed ID, so this is a reduced-corpus confirmation. Run fixed finalists once. Report normalized query and source overlap. This checks transfer to a new project workload. Public pretraining overlap cannot be ruled out. Use binary relevance as in Phase 3. Leave the archived final judgments unopened.

Use a bounded successive screen. Require no observed drop in either Recall@10 or nDCG@10 versus full L2 on validation and confirmation to replace the ranker. Check the NFCorpus regression slice too. Retain all candidates in the default service if the gate fails. No hosted inference, no public deployment.

## Measurement checkpoint

The [initial timer probe](../evaluation/reports/phase4x/http-before.json) exposed short Windows monotonic spans resolving to zero. Use the [high resolution serial baseline](../evaluation/reports/phase4x/http-serial.json) for comparisons. Uncached Uvicorn over loopback, three generated PDFs, 24 requests per concurrency level, one workspace, four API workers. Timed stage sums divided by total client time include overlapping branches and nested calls. The polling loop reads job status directly, keeping public API rate limits intact. The first build includes cold initialization. No secrets, raw documents or indexes in reports.
