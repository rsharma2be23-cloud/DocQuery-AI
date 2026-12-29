# Phase 3A retrieval decision

Keep Phase 2 equal RRF with L2 ONNX INT8 at 20. Learned routing saved 39% of scored pairs on SciFact and 20% on NFCorpus. It improved held nDCG but lost Recall@10 on both workloads. Neither adaptive policy achieved 300 ms p95. Only the rule reached 5 QPS on SciFact. Plain RRF remains a strong speed option.

## Full-corpus development measurements

SciFact uses 182 held queries over 5,183 abstracts. NFCorpus uses 323 dev queries over 3,633 documents. All queries count, including empty outputs. Each row gives mean quality, uncached warm p50 and p95 in ms, serial requests/s, process CPU percentage, peak working set in MiB, mean scored pairs and failure count.

|Data|Policy|R5|R10|MRR10|nDCG10|p50|p95|QPS|CPU %|MiB|Pairs|Failed|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|SciFact|Dense|.7641|.8339|.6875|.7134|8.7|12.1|111.31|138|271|0|0|
|SciFact|BM25S|.6386|.7368|.5595|.5930|1.8|2.3|550.78|33|389|0|0|
|SciFact|RRF|.7794|.8362|.6879|.7149|8.6|11.7|112.88|123|389|0|0|
|SciFact|INT8 20|.7781|.8722|.6720|.7124|909.0|1205.8|.0058|103|738|19.94|0|
|SciFact|Balanced|.7588|.8215|.6647|.6933|29.4|37.1|33.41|113|744|0|0|
|SciFact|Rule|.7827|.8430|.6892|.7165|185.8|474.7|5.67|114|650|8.18|0|
|SciFact|Learned|.7745|.8595|.6944|.7241|225.0|559.7|4.10|125|679|12.18|0|
|NFCorpus|Dense|.1006|.1362|.5064|.3043|7.0|9.3|139.48|88|389|0|0|
|NFCorpus|BM25S|.0768|.1024|.4554|.2545|1.7|2.3|604.83|29|416|0|30|
|NFCorpus|RRF|.1009|.1374|.5122|.3092|5.9|7.5|159.62|108|416|0|0|
|NFCorpus|INT8 20|.1050|.1447|.5415|.3226|735.1|912.6|1.38|104|835|18.78|0|
|NFCorpus|Balanced|.1005|.1368|.5087|.3039|22.9|29.6|45.83|133|835|0|0|
|NFCorpus|Rule|.1064|.1380|.5428|.3146|229.0|585.3|3.87|120|739|13.02|0|
|NFCorpus|Learned|.1054|.1401|.5493|.3214|262.1|597.4|3.58|122|739|14.97|0|

Historical INT8 and balanced timings come from recovered runs. SciFact 175 recorded 31,215,640 ms. Omitting only that timing gives 1.065 QPS. Separate 32-query CPU probes selected by ID hash measured INT8 p95 of 662 and 588 ms respectively, so machine conditions vary substantially. CPU is summed process time divided by measured wall time, with 100% representing one core. Historical CPU uses only those probes. Peaks include earlier configurations in the same process. Empty or degraded responses count as failures. NFCorpus BM25S failed on 9.29%, all others on 0%.

## Paired checks

A bypass skips all pair scoring. Count it as incorrect if Recall@5, Recall@10 or nDCG@10 falls below deployed INT8 on that query.

|Data|Policy|Bypass|Incorrect among bypasses|
|---|---|---:|---:|
|SciFact|Rule|75/182 (41.2%)|10/75 (13.3%)|
|SciFact|Learned|65/182 (35.7%)|0/65 (0%)|
|NFCorpus|Rule|46/323 (14.2%)|19/46 (41.3%)|
|NFCorpus|Learned|88/323 (27.2%)|35/88 (39.8%)|

SciFact 153 and 154 lost .631 nDCG each on sparse exits despite fused positives at ranks 5 and 4. Both controllers missed rank 12 on query 197 with depth 10 and rank 16 on PLAIN-3084 with hybrid bypass. Agreement alone misses useful lower-ranked evidence.

Phase 2 trial 4 also changed fusion and sparse depth. A separate 32-query NFCorpus comparison held RRF fixed. Five versus 20 scored candidates gave .1031 vs .1130 R5, .1345 vs .1497 R10, .3139 vs .3153 nDCG and .5104 vs .4828 MRR. PLAIN-2429 lost .50 R10 and .351 nDCG with unchanged reciprocal rank. Its full-corpus fused positives start at 2, 8, 14, 18 and 20. PLAIN-440 has six positives between ranks 6 and 20. Reranking five cannot move any of those into the first five. The expanded corpus differs from the historical confirmation.

## Reproduction

Use the Phase 2 handoff offline environment with RAG_CACHE=off and RAG_RANKER=L2-int8. Run Python modules under evaluation.phase3 in order with the same local generations. Use splits to verify frozen hashes, baseline and measure to fill missing requests, train once if local coefficients are absent, then routes, probes and compare. See [paired deltas](../evaluation/reports/phase3/comparison.json) and adjacent per-query reports. Keep checkpoints under .phase1 and use fresh labels for changed experiments.

Both policies probe both branches before choosing the output ranking. Select SearchOptions(policy="rule") or SearchOptions(policy="learned") explicitly. The classifier uses 439 SciFact fit queries, rewarding nDCG plus half R5 and one quarter R10 minus .001 per candidate. No-hit cases request correction. The auxiliary pairwise model is unused in routing. Validation on 186 queries gave depths 10/20 R5 .6756/.6783, R10 .7455/.7670 and nDCG .5982/.5949. Reserve 10 for selective reranking and 20 for difficult queries. Correction doubles lexical depth to 30 and scores up to 30, an exploratory limit. It fired 101 times for learned NFCorpus routing versus 24 on held SciFact. The results are descriptive development estimates with no final-test evaluation.

### Timing investigation

The local deployed JSON write times for IDs 174, 175 and 176 were 01:36:18, 10:16:34 and 10:16:34 on December 28. The 31,216 second gap agrees with the recorded wall interval. The request returned ten hits with 20 pairs and no error. Branch counters are zero and no per-request process CPU trace survives. A suspended or stalled process is plausible but the cause cannot be established. Excluding only this duration, 181 requests give p50 906.92 ms, p95 1197.35 ms, maximum 2253.74 ms and 1.0655 QPS. All 182 still contribute to quality and the primary timing table.
