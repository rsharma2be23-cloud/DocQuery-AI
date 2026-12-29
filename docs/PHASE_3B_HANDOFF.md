# Phase 3B · ranking and embedding experiments

Keep equal RRF, MiniLM and the 20-candidate INT8 cross-encoder. Neither supervised alternative preserved independent retrieval quality. No application switch loads these experimental weights.

## Warm serial retrieval

All 182 held SciFact and 323 NFCorpus development queries, cache off. R5, R10, RR and DCG denote mean recall at five and ten, MRR@10 and nDCG@10. The first and fourth rows per dataset reuse [Phase 3A](PHASE_3A.md) measurements including the outlier. Machine conditions differed. New runs used live branches and full corpora, reconstructed score tuples from diagnostics, and counted the reconstruction overhead. Peak process MiB includes previous modes. No failed requests in these rows.

|Dataset|Mode|R5|R10|RR|DCG|p95 ms|QPS|MiB|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|SciFact|RRF|.7794|.8362|.6879|.7149|11.7|112.88|389|
|SciFact|65% dense RRF|.7881|.8284|.6877|.7153|17.1|91.71|479|
|SciFact|LambdaMART|.7082|.7693|.6746|.6800|17.4|69.87|479|
|SciFact|INT8 ×20|.7781|.8722|.6720|.7124|1205.8|.0058|738|
|SciFact|LambdaMART + selective|.7137|.7693|.6729|.6812|189.0|17.04|765|
|NFCorpus|RRF|.1009|.1374|.5122|.3092|7.5|159.62|416|
|NFCorpus|65% dense RRF|.0993|.1358|.5086|.3089|8.7|145.97|851|
|NFCorpus|LambdaMART|.0759|.1108|.4819|.2657|14.6|85.55|851|
|NFCorpus|INT8 ×20|.1050|.1447|.5415|.3226|912.6|1.38|835|
|NFCorpus|LambdaMART + selective|.0772|.1108|.5122|.2714|177.6|11.01|851|

[LightGBM 4.6.0](../evaluation/reports/phase3/lambda.json) used 48 seven-leaf trees, 391 fit groups, 434 retrieved positives and 1,443 weak negatives. The remaining queries lacked a usable pair. Version 1 fields contain inference signals only. Heading falls back to title. RRF score, RRF gap and dense gap dominated gain (3661, 2092, 1283). Several features including intent had zero gain. Negative sampling may bias rankings because selected negatives omit high cross-encoder hits. The selective arm scores six when the top margin is below .65. It cannot rescue rank 11. Its external paired DCG difference against INT8 was −.0512 (95% query bootstrap −.0665 to −.0360, 2,000 resamples). [All intervals and pair counts](../evaluation/reports/phase3/ranking.json). Related queries may be correlated.

## Contrastive training

[Mining ledger](../evaluation/reports/phase3/mining.json) covers 439 fit queries, 490 positive associations and 1,618 unjudged candidates per arm. Exclude each query's positives, cross-encoder top three, near duplicates and high containment. Hard strata include numeric mismatches (176), shared technical identifiers (125) and dense, BM25 and fused candidates (439 each). These are plausible distractors, with residual false-negative risk. Numbers can include identifier digits. Ordinary negatives are seeded draws outside the candidate union. Training uses no held judgments. The shared public corpus means a negative for one query can support another. On a post-training audit 171 held queries had no gold document in either arm's examples. Independent documents are a different corpus.

A shared 384 × 384 Sentence Transformers Dense projection learned on frozen FastEmbed MiniLM vectors, with normalization, identity initialization, AdamW, temperature .05, seed 43, batch 16, learning rate .00025 and patience two on validation DCG. Transformer layers stayed frozen. Ordinary loss fell .0405 → .0044 over three epochs, selecting epoch one (.5805 validation DCG). Hard loss fell 1.0119 → .1455 over six, selecting epoch four (.5900). [Model versions, histories, resource use and index signatures](../evaluation/reports/phase3/embeddings.json).

|Dataset|Head|R1|R5|R10|RR|DCG|Unseen DCG|Hard error|Encode / search p95 ms|Docs/s|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|SciFact|Base|.5577|.7641|.8339|.6875|.7134|.7172|.2363|6.36 / 7.26|24.52|
|SciFact|Ordinary|.5577|.7659|.8311|.6857|.7120|.7157|.2363|6.42 / 7.23|25.65|
|SciFact|Hard|.5632|.7832|.8147|.6900|.7125|.7174|.2308|6.18 / 7.20|25.50|
|NFCorpus|Base|.0299|.1008|.1365|.5059|.3039|.3039|.4286|4.34 / 5.13|24.65|
|NFCorpus|Ordinary|.0299|.0998|.1354|.5045|.3028|.3028|.4190|3.81 / 4.52|22.61|
|NFCorpus|Hard|.0283|.0979|.1343|.5022|.3014|.3014|.4095|3.62 / 4.15|25.29|

Search includes encoding and exact normalized flat index lookup. Six private index files distinguish corpus and head. Live probes use 32 hash-selected questions and 32 documents for in-memory index vector construction, excluding persistence. Process peak about 662–678 MiB. Hard error counts the first unjudged deployed hit scoring at least as high as the best gold (182 and 315 comparable). The improvement on this proxy did not transfer to overall external quality.

## Recovery

Use the [Phase 2 offline setup](PHASE_2_HANDOFF.md), requirements-phase3.txt and [Phase 3A inputs](PHASE_3A.md). Keep .phase1/phase3 private. The original partial tuning draft was replaced before its first run.

```powershell
$env:RAG_CACHE="off"
$env:RAG_RANKER="L2-int8"
& $p -m evaluation.phase3.ranking
& $p -m evaluation.phase3.finetune --batch 16 --epochs 6 --lr .00025
& $p -m pytest -q tests/test_phase3_rank.py tests/test_phase3_tuning.py
```

Ranking resumes per query. Missing or incompatible model in the benchmark falls back to RRF plus INT8 and counts as degraded. Training resumes at epoch boundaries with optimizer state. Repeated tuning writes comparison results privately. Use separate working copies for new studies. Verified pushes include 7a94315 (Phase 3A, five focused tests) and d5ec04b (mining and ranking, three). Both tuning tests passed including checkpoint resume. See [progress](ENGINEERING_PROGRESS.md) and [Phase 3C](PHASE_3C_HANDOFF.md) for subsequent hashes and regression results.
