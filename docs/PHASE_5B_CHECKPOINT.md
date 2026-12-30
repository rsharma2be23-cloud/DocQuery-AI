# Phase 5B recovery

Start at verified main f13b51f3ef2fd8c5b0b8227b6ade02ca5a45e339. Preserve the five unrelated untracked paths, Phase 4C holdout and all historical artifacts. Private only, zero spend. No Phase 6 work.

Run from the root with the 4Y offline CPU environment and the CUDA overlay for training. Local checkpoints live in ignored .phase1/5b. Public reports live in evaluation/reports/phase5b. For the current milestone SHA use git log -1 --format=%H -- docs/PHASE_5B_CHECKPOINT.md and compare against git ls-remote origin HEAD refs/heads/main.

## Progress

- Answerability complete. 27 focused tests passed. Cached span.pt holds two epochs, do not repeat training or select on test. 600 held-out examples, baseline/guard/experimental reader false accepts 181/166/95. Keep reader experimental. Next check multi-workspace BM25 residency and serving.

- Reserved article-disjoint SQuAD 2 training subsets excluding articles from the 5A pilot. Two epochs of local MiniLM span training, calibrate only on the second split with minimum 55% positive coverage. Evaluate the third once with fixed policies. No production weights will change.
