# Phase 4Y recovery

Start verified against GitHub main at `d8cc20bdec8d98644fd65266cef06170b312354d`. ₹0, localhost only. Preserve 4B restrictions, all prior reports and final judgments. Follow the offline [4X environment](PHASE_4X_HANDOFF.md) with four L2 threads, cache off and seed 43. Place all temporary files on E under ignored `.phase1/4y`. Run from repo root. Keep checkpoints to resume, inspect existing JSON before running any module. Reports are write-once. Verify this checkpoint's own commit with `git log -1 --format=%H -- docs/PHASE_4Y_CHECKPOINT.md` and `git ls-remote origin refs/heads/main`. Each following checkpoint records the previous verified SHA.

## Plan and boundaries

Diagnose → candidate ablation → genuine single/mixed encoder training → indexed MaxSim and inference → grounded QA → selective prediction → HTTP and scale → regression and handoff. Use development only. Fit on authorized training rows, freeze settings before transfer, reject cross-domain regressions. Prefer paired intervals over isolated wins. Do not start 4C.

## Ledger

1. Baseline complete. Run `python -m evaluation.phase4y.diagnosis`. On 48 archived L2 queries each, nutrition/science missing all gold in 20 was 16/10, then all gold lost in reranking to ten was 1/2. Deeper 100+100 RRF recall@100 was .283/.896. The 12-query uncached trace includes citation construction and JSON encoding. Setup and indexing activity overlapped, use for attribution only. One focused test passed.

GitHub main verified at `8d781408d02226b8e1a70d289f8fddf769ca454e` for the preceding milestone.

2. Candidate screen complete. Run `python -m evaluation.phase4y.candidates NAME` for nfcorpus, scifact and finance. With `RAG_FUSION=agreement` run `python -m evaluation.phase4y.agreement`, then unset. Full nutrition dense + FP32 sparse improved .3086 → .3296 nDCG@10. Agreement improved finance .4795 → .5323 in the exact screen, but live Chroma science/nutrition Recall@20 intervals include zero. Experimental opt-in only. Eight focused tests passed.

GitHub main verified at `35c0a1c0fc9e1cc9b3b6c9b0d3b43f598c092811` for the preceding milestone.

3. Ranking and calibration complete. Run `python -m evaluation.phase4y.late`, repeat with argument `finance`, then `python -m evaluation.phase4y.confidence`. Exact matched pools only (46 nutrition, 48 science, 64 finance). Cached MaxSim p95 5.08/7.04/6.34 ms, excludes indexing. Reject automatic gating at .8 despite improvement in held science AUROC .672 → .848. Four focused tests passed. Candidate CI passed.

GitHub main verified at `adabcf1577f660fed434f89bb77b5005561e6ace` for the preceding milestone.

4. QA complete. Run `python -m evaluation.phase4y.qa` with prepare, large and small separately, then `python -m evaluation.phase4y.judge`. On 36 retrieved prompts raw EM improved 11 → 15 with 1.5B, yet all four missing fields drew answers. Verified fallback reached 17 correct including abstentions at 56.25% answerable coverage. Keep offline. Five focused tests passed. Ranking CI passed.

GitHub main verified at `bb9645b084fa793cf62acdb86c1f5f2486015d57` for the preceding milestone.

5. Scale complete. `python -m evaluation.phase4y.store N` for 1000 and 10000, then `serve N cpu` with DOCQUERY_RETRIEVAL_VIEW=off and `serve N view` with it on, then `updates N` in the same module family. `scale N` also supports 50000 and 100000. Preserve existing stores. A fixture registration bug retired the first orphan 1k generation on startup. Rebuilt and registered it before the HTTP trials. At 10k real passages the compact view reduced four-client exact-hit p95 197 → 16 ms. All HTTP order digests matched. 16 clients overloaded the queue. 100k FAISS synthetic mix had .716 exact overlap@10. 20 focused tests passed. QA CI passed.

GitHub main verified at `8e97276a95a26e7f1407899ea44b15c1d1223f46` for the preceding milestone.

6. Encoder training complete on isolated Torch 2.6.0+cu124. Run `mine`, `panel` on CPU then `train` under the CUDA overlay with CUBLAS_WORKSPACE_CONFIG=:4096:8. Seven focused tests passed. Each of three trained arms updated 3,548,928 parameters for 32 steps. Mixed nDCG changed +.0103 science, +.0013 nutrition and −.0030 finance against frozen FP32 at the same length. Do not reindex. Scale CI passed.

GitHub main verified at `e3a9405045da0b51c859ebdff814a4e8d381ce20` for the preceding milestone.

7. CUDA profile complete. Under the isolated CUDA overlay run `python -m evaluation.phase4y.gpu` then `serve N cuda` with RAG_RANKER=L4-cuda. Repeat 10k on the separate DirectML overlay with L4-dml and label dml. Same L4, same 10k HTTP fixture and compact view. Single-client p95 253.32 → 67.61 ms and four-client 5.25 → 31.36 QPS. Matching returned evidence orders at levels 1–8. Sixteen focused tests and Ruff passed. Training CI passed.
GitHub main verified at `f457815f4c884f90f2cf79e945a87229de73f6fa`. CUDA milestone [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52702942404).

8. Queue ablation complete. Relative to four waiting slots, twelve waiting slots admitted 384/384 versus 39/384 requests over three 128-attempt runs at 16 clients and four workers. Median successful throughput was 30.17 versus 21.53 requests/s. Compare successful latency and 429 counts separately in `evaluation/reports/phase4y/admission-10000.json`. The 12-slot profile is opt-in via `DOCQUERY_REQUEST_QUEUE=12`. Expired queued tasks hold their admission slot until dequeued and skip application work. Twelve focused tests and Ruff passed.
GitHub main verified at `17d19ec81d923583a399f948a1d0820aa28d5a90`. Queue milestone [CI passed](https://github.com/rsharma2be23-cloud/DocQuery-AI/actions/runs/52747043539).

9. Closeout complete. The final local run passed 180 tests, with two upstream deprecation warnings. Ruff passed. MLflow read back 2,916 metrics across 26 reports. The [handoff](PHASE_4Y_HANDOFF.md) records the commands and verified milestones. Inspect the closeout commit and its push workflow to confirm the latest remote state.

## Next

Phase 4Y is complete. There are no remaining Phase 4Y actions. Phase 4C has separate authorization and remains pending.
