# Phase 7 checkpoint

Started from verified `21bfc7cdd4691b0a852430da119a639037fe42ac`. Windows, RTX 3050 Laptop 4096 MiB, 16.54 GB RAM, Python 3.12.4 with isolated Torch 2.6.0+cu124. Private deployment only. No changes to historical results, datasets or model defaults. Local caches under ignored `.phase1/7`.

## Preregistration before experiments

* A uses the 1,271 disclosed Phase 4C rows for retrospective attribution only. No tuning on those judgments. Use linear graded DCG and unique document IDs. Decompose ideal minus actual into candidate and ranking gaps. Oracle results are unattainable diagnostics. Exact search isolates ANN effects.
* B–F use full SciFact and NFCorpus corpora. Use 64 hash-ordered unique queries per domain from the existing Phase 3 validation and external groups for development, then the next 32 for calibration. No confirmation access during selection. Training uses disjoint SciFact fit and FiQA train queries only, removing query matches to evaluation and positive-document overlap with development/calibration. No human gold claims. Public upstream contamination cannot be ruled out.
* G reserves previously unused BEIR ArguAna and SCIDOCS. Full unfiltered corpora, first 100 positive-judged test queries per domain sorted by SHA256 of query ID (budget fixed before labels), report duplicates and prior matches. Apply standard BEIR self-match exclusion to every arm. No inspection of confirmation judgments until a committed configuration freeze. No tuning afterward. Keep results separate from Phase 4C.
* Primary contrast is maximum accuracy versus fast L4 on pooled confirmation nDCG@10. Require paired 95% bootstrap lower bound above zero (2,000 resamples, seed 43), neither domain down more than .02 nDCG, no pooled Recall@10 regression, no failed requests and bounded resources for optional promotion. Other contrasts exploratory, report Holm-adjusted paired randomization tests across profiles. Secondary metrics include nDCG@1/5/20, MRR@10, MAP@20, P@K, Recall@K, candidate coverage and success. No default change. Prefer highest pooled development nDCG@10 subject to calibration transfer, select a lower-cost balanced profile, measure serial warm latency separately from throughput and setup.
* H runs regression and integration checks, reports limitations and verifies GitHub CI. Every wave records the preceding verified SHA here. The latest checkpoint commit itself is available via `git log -1 -- docs/PHASE_7_CHECKPOINT.md`.

## A · Diagnosis

`python -m evaluation.phase7.diagnosis` with 4Y CPU settings reproduced 0.4426 nDCG@10 and .5012 candidate recall. Candidate vs ordering headroom .4030 vs .1544. Exact dense top-15 overlap .9889. Wider RRF @100 recall .6459, below dense alone .6575. Test score weighting, dense alternatives and learned sparse. Archived raw run JSON and vector blocks required. Per-query outputs and domain means in evaluation/reports/phase7/diagnosis*.json. Technical, short, missing-title and long-text flags are proxies. Document-level judgments cannot establish ambiguous intent or a causal chunk error. Next B. Confirmation unopened.

## B · Full development candidates

Verified A `e666ba8ba2788cfc426939eeee8338bda1b90bae`. Run `evaluation.phase7.assets granite ettin teacher`, then `evaluation.phase7.candidates mini bm25 technical tuned title plus char small base granite splade` and `evaluation.phase7.fusion` with 4Y CUDA overlay. 3 focused tests passed. See B-*.json, split-*.json and unique-*.json. Granite + technical BM25 (duo) reached .7862/.3103 nDCG@10 and .9531/.2602 Recall@20, advancing alongside Granite alone. FP SPLADE helps NFCorpus more than SciFact. Development and calibration are query-disjoint, shared parents remain (8/326). CPU BGE-small control still building in parallel, collect before F. C shared pools are running. Cached corpus-only preparation started without opening confirmation queries or judgments. Costs under concurrent work are exploratory.

## C · Shared-pool reranking

Verified B `337ac7d62ae25eda6a012f8b569ec55ea326b096`. Recovered all completed blocks, including BGE small (.7684/.2762). No confirmation labels opened. BGE base reranker, Ettin 150M, MiniLM L4 CUDA, CPU L2/L6, Ettin 32M and restricted precomputed ColBERT all ran. C-*.json includes the pool name to avoid collisions. Superseded draft exports retained privately. Run tournament and residual per report. The .65 Granite / .35 Ettin mixture reached .8004/.3177 development nDCG. L4 alone lost 13 correct SciFact first hits and gained 3. See rerank-loss.json. Four focused tests passed. Corpus-only SCIDOCS indexing in progress. D rewrite and chunk blocks cached. Next D semantic grouping, E training and F selection.

## D · Representations

Verified C `2bed34800c9099023eab2085e8fd297cb92cbc53`. Five tests passed. Qwen 0.5B Q4_K_M generated retrieval aids only. The first 24 per domain showed a HyDE gain (.7846→.8172 and .2788→.2873), so extend to 64 in F. Centroid feedback .7957/.3070, semantic window grouping .7094/.2783 with E5-small. Development indexes reused. See D-*.json. The CPU MiniLM and CUDA Granite SCIDOCS builds use corpus.jsonl only. No confirmation access. Run transform and semantic per report. Next E.

## E · Supervision

Verified D `014e9c5741eaf5e6b6641b99c59c3f2c6c14d383` and CI 52965846619. Run mine, train embed rerank, ltr. 96 SciFact fit and 48 FiQA train queries mined with MiniLM and BM25 then L4 filtered, cached privately. Frozen Granite plus trained 49,152-parameter residual adapter improved development on both domains, mixed .7931/.3118 vs frozen .7871/.3010. L4 last block, pooler and classifier fine-tuning changed 1,922,658 values, .7048/.2938 vs .7044/.2941. Reject standalone replacement. Auxiliary development fusion trained on one development domain at a time, transferred to the other with swap-weighted logistic loss. Seven tests passed. See E-*, train-*, mining.json, ltr.json. F will test combinations and calibration before freezing. Confirmation judgments still sealed.

## F · Configuration freeze before labels

Verified E `6693b8b1827a332052055c65122060f943eb876a` and CI 52966479531. 20 focused tests passed. Development ledger has 182 paired comparisons, including nested pilots. See shortlist, calibration and freeze JSON. Highest dev .5634 hardmix + Ettin lost .020075 on calibration SciFact vs Granite, outside the .02 tolerance. Next eligible .5628 hybrid + L4 advanced. Balanced uses exact Granite. Maximum blends .35 technical lexical weight with Granite and top-three feedback, then .15 normalized L4 score over 50. No trained weights needed. Calibration nDCG .7256/.3046 for maximum vs .7386/.2880 for balanced. Frozen JSON SHA-256 `f0959d6b73ed0a7946585a8fa4c1267e286f3c6c080f82bb50bb7d881204f156`. Profile code fingerprints embedded. Corpus-only indexes prepared. Confirmation queries and qrels remain unopened through this commit. Next run the confirmation commands in PHASE_7_REPRODUCTION.md only after remote verification. Bare is identical to balanced and reuses its scores. Keep deployment private.

## G1 · Public confirmation

Independently verified F `6ff27ab10c64e61a6cc9dc0d5ee1960de1b4e2f8` before opening any reserved judgments. Its CI 52968492822 passed. Frozen configuration passed all five gates, nDCG .3052→.4026, paired gain CI [.0634,.1314], 1,000 completed searches with zero errors across five distinct arms. Balanced .3964, advantage of maximum inconclusive. See confirmation.json, ablation.json and audit.json. Three focused artifact/statistics tests passed. No tuning. Disclosed Phase 4C regression continues, resume with confirm balanced then maximum scifact nfcorpus fiqa. Full results short-circuit, partial runs resume by ID. Next historical report, PDF CLI integration, final docs and CI.

## G2 · Disclosed cohort

Verified G1 `80f85df4660488f6924c0a48a44d2c67f637861c`. Completed historical regression on all 1,271 queries with no errors in either new profile. Balanced .5088, maximum .5228 vs .4426 archival L4. Four targeted tests passed. Both charts parsed as SVG. See PHASE_7_RESULTS.md, historical.json, frontiers.json. Next finish H, verify local and CI tests, documentation and handoff.

## H · Local integration and closeout

Verified G2 and PDF integration commit `aa8fc6973a44769c0a3539d465576868f2a6d8e6`. G1 CI 52969295341 succeeded. The temporary local command passed both real-model PDF checks. The original CPU API demo passed. All 218 local tests passed in 24.88 s with two existing deprecation warnings, lint passed, and all 14 focused Phase 7 tests passed. All 457 public JSON files parsed. All 198 checked relative documentation links resolved. The CI workflow now includes Phase 7 tests. No service default changes. Keep private and preserve the held-out archives. ₹0 paid spend.

Use PHASE_7_HANDOFF.md and PHASE_7_RESULTS.md. The only remaining publication check after committing this entry is to compare `git rev-parse HEAD` to `git ls-remote origin HEAD refs/heads/main` and verify both GitHub jobs for that exact SHA. If resuming, inspect those checks before doing anything else. No benchmark, training or index reruns are needed. The workflow receipt on the final commit is the authoritative CI result.
