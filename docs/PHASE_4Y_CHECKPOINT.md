# Phase 4Y recovery

Start verified against GitHub main at `d8cc20bdec8d98644fd65266cef06170b312354d`. ₹0, localhost only. Preserve 4B restrictions, all prior reports and final judgments. Follow the offline [4X environment](PHASE_4X_HANDOFF.md) with four L2 threads, cache off and seed 43. Place all temporary files on E under ignored `.phase1/4y`. Run from repo root. Keep checkpoints to resume, inspect existing JSON before running any module. Reports are write-once. Verify this checkpoint's own commit with `git log -1 --format=%H -- docs/PHASE_4Y_CHECKPOINT.md` and `git ls-remote origin refs/heads/main`. Each following checkpoint records the previous verified SHA.

## Plan and boundaries

Diagnose → candidate ablation → genuine single/mixed encoder training → indexed MaxSim and inference → grounded QA → selective prediction → HTTP and scale → regression and handoff. Use development only. Fit on authorized training rows, freeze settings before transfer, reject cross-domain regressions. Prefer paired intervals over isolated wins. Do not start 4C.

## Ledger

1. Baseline complete. Run `python -m evaluation.phase4y.diagnosis`. On 48 archived L2 queries each, nutrition/science missing all gold in 20 was 16/10, then all gold lost in reranking to ten was 1/2. Deeper 100+100 RRF recall@100 was .283/.896. The 12-query uncached trace includes citation construction and JSON encoding. Setup and indexing activity overlapped, use for attribution only. One focused test passed.

GitHub main verified at `8d781408d02226b8e1a70d289f8fddf769ca454e` for the preceding milestone.

2. Candidate screen complete. Run `python -m evaluation.phase4y.candidates NAME` for nfcorpus, scifact and finance. With `RAG_FUSION=agreement` run `python -m evaluation.phase4y.agreement`, then unset. Full nutrition dense + FP32 sparse improved .3086 → .3296 nDCG@10. Agreement improved finance .4795 → .5323 in the exact screen, but live Chroma science/nutrition Recall@20 intervals include zero. Experimental opt-in only. Eight focused tests passed.

## Next

Run encoder adaptation from the cached `mine` and `panel` outputs when isolated CUDA is ready. While downloading, precompute bounded token rankings, QA and confidence experiments. Baseline CI passed.
