# Phase 5B recovery

Start at verified main f13b51f3ef2fd8c5b0b8227b6ade02ca5a45e339. Preserve the five unrelated untracked paths, Phase 4C holdout and all historical artifacts. Private only, zero spend. No Phase 6 work.

Run from the root with the 4Y offline CPU environment and the CUDA overlay for training. Local checkpoints live in ignored .phase1/5b. Public reports live in evaluation/reports/phase5b. For the current milestone SHA use git log -1 --format=%H -- docs/PHASE_5B_CHECKPOINT.md and compare against git ls-remote origin HEAD refs/heads/main.

## Progress

- Previous main verified at 2982220991690e9d482f50ebdeb7a5c89b480cf3. Implementation finished at verified 2982220991690e9d482f50ebdeb7a5c89b480cf3. Full local suite 204 passed with two deprecation warnings and Ruff passed. GitHub run 52810190638 passed. Final README, handoff and release report complete. Public release remains blocked by nine CVEs and answer acceptance on missing evidence. Keep the CUDA residency profile opt-in. For documentation closeout CI and remote receipt use the handoff commands.

- Previous main verified at e02b62d5f8d935361e09a820756890004d699a05. Scoped resident-cache invalidation passed 19 focused tests. Follow-up on 17 rejections during unrelated builds achieved 390/390 steady, 24/32 burst rejections. Preserve load-multi.json from de599e9 alongside load-scoped.json. Finish documentation and verify latest full suite and CI.

- Previous main verified at a9dc54a5a0787ca26899d22f829f916f9a3c4209. GitHub job 163466431263 passed all 10 native/Docker checks. RESULT5B saved to real-model.json. Fresh challenge 10/12 semantic, 6/6 operational controls and 5/5 recovery probes. 12 focused tests passed. Next full local suite, documentation, final CI.

- Previous main verified at 5b8819b91f947127c9e326b981c1643cb6015549. Container harness passes on Windows host, 24/24 real retrieval requests with stage checks. Local Docker CLI unavailable. Use GitHub Actions container job, collect RESULT5B and verify restore before claiming parity. Then complete the challenge suite and release review.

- Previous main verified at de599e91ad8027f0a15c804f61b8a0a4e88cc096. Storage and runtime risk review complete. Re-resolved unchanged Linux lock, audited 112 pins, nine CVEs still open. 16 tests and five real PDF recovery checks passed. Next run model-backed container CI.

- Previous main verified at a57ee8f076d0fa9eb614ac404dea83382f5506e2. Serving complete. 15 focused tests passed. CUDA with RAG_LEXICAL_RESIDENCY=multi, 373/390 versus 188/390 at 6/s. Matching payload fingerprints, 12/12 separate local generations each. Keep opt-in. Next finish runtime controls and audit.

- Answerability complete. 27 focused tests passed. Cached span.pt holds two epochs, do not repeat training or select on test. 600 held-out examples, baseline/guard/experimental reader false accepts 181/166/95. Keep reader experimental. Next check multi-workspace BM25 residency and serving.

- Reserved article-disjoint SQuAD 2 training subsets excluding articles from the 5A pilot. Two epochs of local MiniLM span training, calibrate only on the second split with minimum 55% positive coverage. Evaluate the third once with fixed policies. No production weights will change.
