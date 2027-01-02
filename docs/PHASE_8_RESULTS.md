# Phase 8 results

The deployable change is optional CUDA graph replay. Depth 32 failed the quality gate. The passage reader is an offline experiment. [Report](PHASE_8_OPTIMIZATION_REPORT.md) · [Handoff](PHASE_8_HANDOFF.md) · [Artifacts](../evaluation/reports/phase8/)

## Comparable historical regression

All 1,271 disclosed queries. The earliest complete matched baseline is the CPU reference. The older 48-query legacy run cannot populate this table. Gains compare the Phase 8 challenger with Phase 7 Maximum. [Archived results](../evaluation/reports/phase7/historical.json) · [Matched differences](../evaluation/reports/phase8/historical.json)

| Metric | Original comparable baseline | Phase 4C CUDA | Phase 7 Maximum | Phase 8 challenger | Absolute gain | Relative gain | Benchmark context |
|---|---:|---:|---:|---:|---:|---:|---|
| ndcg@1 | 0.3875 | 0.4363 | 0.5118 | 0.5098 | -0.00197 | -0.38% | pooled |
| ndcg@10 | 0.4156 | 0.4426 | 0.5228 | 0.5233 | +0.00053 | +0.10% | pooled |
| rr@10 | 0.4912 | 0.5290 | 0.6068 | 0.6074 | +0.00057 | +0.09% | pooled |
| recall@10 | 0.4524 | 0.4618 | 0.5376 | 0.5381 | +0.00052 | +0.10% | pooled |
| candidate_recall | 0.5012 | 0.5012 | 0.5952 | 0.5948 | -0.00039 | -0.07% | pooled |
| ap@20 | 0.3172 | 0.3447 | 0.4199 | 0.4203 | +0.00040 | +0.09% | pooled |
| ndcg@10 | 0.6566 | 0.6995 | 0.7763 | 0.7748 | -0.00155 | -0.20% | scifact |
| ndcg@10 | 0.3246 | 0.3407 | 0.3929 | 0.3923 | -0.00064 | -0.16% | nfcorpus |
| ndcg@10 | 0.3493 | 0.3745 | 0.4701 | 0.4722 | +0.00207 | +0.44% | fiqa |

## Independent confirmation

Each domain contributes 200 new queries. Recall and nDCG use the final list. Candidate recall uses the first 20 before reranking. QPS is serial. [All predictions and contrasts](../evaluation/reports/phase8/confirmation.json)

| Collection | Profile | nDCG@1 | nDCG@10 | MRR@10 | R@10 | Candidate R@20 | p50 / p95 / p99 ms | QPS | Failed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled | Balanced | 0.3300 | 0.4411 | 0.4758 | 0.5856 | 0.6581 | 27.3 / 50.6 / 52.7 | 33.1 | 0 |
| pooled | Replay | 0.3325 | 0.4414 | 0.4771 | 0.5856 | 0.6586 | 12.2 / 25.4 / 25.9 | 57.2 | 0 |
| pooled | Maximum | 0.3100 | 0.4297 | 0.4528 | 0.5745 | 0.6607 | 117.5 / 165.7 / 207.9 | 8.2 | 0 |
| pooled | Hybrid | 0.3125 | 0.4307 | 0.4544 | 0.5796 | 0.6607 | 28.1 / 32.9 / 35.2 | 38.4 | 0 |
| pooled | Depth 32 | 0.3100 | 0.4252 | 0.4502 | 0.5603 | 0.6607 | 69.4 / 113.1 / 132.8 | 12.6 | 0 |
| arguana | Balanced | 0.3600 | 0.6202 | 0.5330 | 0.8950 | 0.9650 | 27.0 / 50.6 / 52.9 | 32.8 | 0 |
| arguana | Replay | 0.3600 | 0.6202 | 0.5330 | 0.8950 | 0.9650 | 24.9 / 25.7 / 26.0 | 42.3 | 0 |
| arguana | Maximum | 0.3650 | 0.6190 | 0.5342 | 0.8850 | 0.9650 | 135.1 / 176.0 / 208.5 | 7.3 | 0 |
| arguana | Hybrid | 0.3600 | 0.6156 | 0.5284 | 0.8900 | 0.9650 | 29.6 / 31.9 / 33.6 | 35.1 | 0 |
| arguana | Depth 32 | 0.3700 | 0.6138 | 0.5347 | 0.8600 | 0.9650 | 94.8 / 121.3 / 145.6 | 10.5 | 0 |
| scidocs | Balanced | 0.3000 | 0.2620 | 0.4187 | 0.2762 | 0.3512 | 27.4 / 50.6 / 52.1 | 33.3 | 0 |
| scidocs | Replay | 0.3050 | 0.2626 | 0.4212 | 0.2762 | 0.3522 | 11.3 / 12.4 / 14.9 | 88.2 | 0 |
| scidocs | Maximum | 0.2550 | 0.2404 | 0.3713 | 0.2639 | 0.3564 | 105.2 / 130.3 / 140.2 | 9.3 | 0 |
| scidocs | Hybrid | 0.2650 | 0.2458 | 0.3804 | 0.2692 | 0.3564 | 23.3 / 33.6 / 35.8 | 42.5 | 0 |
| scidocs | Depth 32 | 0.2500 | 0.2366 | 0.3657 | 0.2607 | 0.3564 | 62.6 / 70.2 / 76.2 | 15.9 | 0 |

### Paired nDCG@10 differences

| Sample | Difference | Δ | Relative | 95% interval | W / T / L | Paired dz |
|---|---|---:|---:|---|---|---:|
| history | challenger-balanced | +0.01452 | +2.85% | [+0.00813, +0.02128] | 321 / 717 / 233 | 0.119 |
| history | challenger-maximum | +0.00053 | +0.10% | [-0.00195, +0.00312] | 127 / 1024 / 120 | 0.011 |
| fresh | challenger-balanced | -0.01588 | -3.60% | [-0.02786, -0.00369] | 70 / 207 / 123 | -0.130 |
| fresh | challenger-hybrid | -0.00555 | -1.29% | [-0.01507, +0.00375] | 56 / 253 / 91 | -0.058 |
| fresh | challenger-maximum | -0.00453 | -1.05% | [-0.01103, +0.00149] | 30 / 311 / 59 | -0.073 |
| fresh | hybrid-replay | -0.01064 | -2.41% | [-0.01848, -0.00258] | 62 / 232 / 106 | -0.127 |
| fresh | replay-balanced | +0.00031 | +0.07% | [+0.00000, +0.00094] | 1 / 399 / 0 | 0.050 |
| fresh | replay-maximum | +0.01166 | +2.71% | [+0.00180, +0.02159] | 113 / 220 / 67 | 0.115 |

## Resource frontiers

Green marks the observed nondominated points. Warm prepared search excludes PDF ingestion and HTTP. The storage panel is a separate development experiment. Full and compressed scans differ in representation precision. Centroid pruning also changes candidate selection. [Values](../evaluation/reports/phase8/frontiers.json)

![ranking comparison](../evaluation/reports/phase8/ranking.svg)

![recall comparison](../evaluation/reports/phase8/recall.svg)

![memory comparison](../evaluation/reports/phase8/memory.svg)

![storage comparison](../evaluation/reports/phase8/storage.svg)

![risk comparison](../evaluation/reports/phase8/risk.svg)

## Passage verification

Reference matches and citation measures are proxies on a supplied paragraph. [Predictions, calibration and curves](../evaluation/reports/phase8/I-qa.json)

| Metric | Guard | Reader |
|---|---:|---:|
| false_accept | 167.0000 | 73.0000 |
| far | 0.5475 | 0.2393 |
| frr | 0.2678 | 0.1085 |
| coverage | 0.7322 | 0.8915 |
| abstention_f1 | 0.5287 | 0.8155 |
| correct_with_abstention | 0.5383 | 0.8133 |
| reference_precision | 0.4830 | 0.7619 |
| unsupported_proxy | 0.5170 | 0.2381 |
| verbatim | 1.0000 | 1.0000 |
| citation_precision | 0.4830 | 0.7619 |
| citation_recall | 0.6271 | 0.8678 |
| auroc | 0.5923 | 0.9164 |
| auprc | 0.5661 | 0.9260 |
| brier | 0.4100 | 0.1334 |
| ece | 0.4100 | 0.1095 |
