# Phase 4Y recovery

Start verified against GitHub main at `d8cc20bdec8d98644fd65266cef06170b312354d`. ₹0, localhost only. Preserve 4B restrictions, all prior reports and final judgments. Follow the offline [4X environment](PHASE_4X_HANDOFF.md) with four L2 threads, cache off and seed 43. Place all temporary files on E under ignored `.phase1/4y`. Run from repo root. Keep checkpoints to resume, inspect existing JSON before running any module. Reports are write-once. Verify this checkpoint's own commit with `git log -1 --format=%H -- docs/PHASE_4Y_CHECKPOINT.md` and `git ls-remote origin refs/heads/main`. Each following checkpoint records the previous verified SHA.

## Plan and boundaries

Diagnose → candidate ablation → genuine single/mixed encoder training → indexed MaxSim and inference → grounded QA → selective prediction → HTTP and scale → regression and handoff. Use development only. Fit on authorized training rows, freeze settings before transfer, reject cross-domain regressions. Prefer paired intervals over isolated wins. Do not start 4C.

## Ledger

1. Baseline complete. Run `python -m evaluation.phase4y.diagnosis`. On 48 archived L2 queries each, nutrition/science missing all gold in 20 was 16/10, then all gold lost in reranking to ten was 1/2. Deeper 100+100 RRF recall@100 was .283/.896. The 12-query uncached trace includes citation construction and JSON encoding. Setup and indexing activity overlapped, use for attribution only. One focused test passed.

## Next

Finish full NFCorpus FP32 SPLADE blocks and compare against a matched exact retrieval control. CUDA and model downloads may still be in progress. Check `.phase1/4y`, then `python -m evaluation.phase4y.assets` for missing artifacts only.
