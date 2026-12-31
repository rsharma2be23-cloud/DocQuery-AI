# Matched ranking comparisons

The CPU baseline is the validated MiniLM L2 INT8 system. The pre-optimization legacy implementation has only 48 archived observations and cannot fill a 1,271-query column. The historical fast column reuses the same L4 evidence as Phase 4C CUDA. Public confirmation uses fresh L2 and L4 runs. Compare quality within each cohort. Relative changes use unrounded values.

The domain tables show nDCG@10. Bootstrap intervals are paired by query. Holm correction covers the comparisons against fast within each table row, including the duplicate bare control on confirmation. Quality includes failures. Timing covers successful calls and goodput includes time spent on failures. These are serial, local search calls. Historical CPU and fast timing includes initial model and index effects and comes from a different run date.

## Public confirmation

[Machine-readable summary](../evaluation/reports/phase7/confirmation.json) · 200 paired queries

|Metric|Comparable CPU baseline|Phase 4C CUDA|Phase 7 fast|Balanced|Maximum|Maximum vs fast|Context|
|---|---:|---:|---:|---:|---:|---:|---|
|nDCG@1|0.1250|—|0.2000|0.2600|0.2700|+35.0%|2 × 100|
|nDCG@5|0.1402|—|0.2617|0.3596|0.3602|+37.7%|2 × 100|
|nDCG@10|0.1948|—|0.3052|0.3964|0.4026|+31.9%|2 × 100|
|nDCG@20|0.2641|—|0.3388|0.4280|0.4307|+27.1%|2 × 100|
|MRR@10|0.2127|—|0.3135|0.4190|0.4225|+34.8%|2 × 100|
|MAP@20|0.1479|—|0.2376|0.3174|0.3240|+36.4%|2 × 100|
|precision@10|0.0670|—|0.0825|0.1045|0.1040|+26.1%|2 × 100|
|recall@1|0.0573|—|0.1320|0.1720|0.1900|+43.9%|2 × 100|
|recall@5|0.1710|—|0.3432|0.4550|0.4437|+29.3%|2 × 100|
|recall@10|0.3155|—|0.4545|0.5433|0.5505|+21.1%|2 × 100|
|recall@20|0.5533|—|0.5533|0.6415|0.6350|+14.8%|2 × 100|
|Candidate R@20|0.5533|—|0.5533|0.6415|0.6438|+16.4%|2 × 100|
|Success@10|0.4800|—|0.6300|0.7500|0.7500|+19.0%|2 × 100|

|Domain|CPU|Fast|Balanced|Maximum|Paired gain vs fast [95% CI]|Holm p|
|---|---:|---:|---:|---:|---:|---:|
|arguana|0.2293|0.4455|0.5558|0.5747|+0.1292 [+0.0691, +0.1940]|0.0012|
|pooled|0.1948|0.3052|0.3964|0.4026|+0.0974 [+0.0634, +0.1314]|0.0005|
|scidocs|0.1603|0.1648|0.2370|0.2305|+0.0656 [+0.0424, +0.0919]|0.0005|
|Macro|0.1948|0.3052|0.3964|0.4026|—|—|

|Arm|Calls|Errors|p50 ms|p95 ms|p99 ms|Serial successes/s|
|---|---:|---:|---:|---:|---:|---:|
|cpu|200|0|249.7|552.4|605.8|3.20|
|fast|200|0|54.6|98.8|115.0|16.24|
|balanced|200|0|27.7|42.9|55.6|33.34|
|maximum|200|0|113.7|157.8|179.6|8.28|

![confirmation quality and latency](phase7-confirmation.svg)

## Disclosed Phase 4C regression

[Machine-readable summary](../evaluation/reports/phase7/historical.json) · 1,271 paired queries

|Metric|Comparable CPU baseline|Phase 4C CUDA|Phase 7 fast|Balanced|Maximum|Maximum vs fast|Context|
|---|---:|---:|---:|---:|---:|---:|---|
|nDCG@1|0.3875|0.4363|0.4363|0.4890|0.5118|+17.3%|4C cohorts|
|nDCG@5|0.3997|0.4339|0.4339|0.5016|0.5146|+18.6%|4C cohorts|
|nDCG@10|0.4156|0.4426|0.4426|0.5088|0.5228|+18.1%|4C cohorts|
|nDCG@20|0.4222|0.4453|0.4453|0.5163|0.5327|+19.6%|4C cohorts|
|MRR@10|0.4912|0.5290|0.5290|0.5888|0.6068|+14.7%|4C cohorts|
|MAP@20|0.3172|0.3447|0.3447|0.4052|0.4199|+21.8%|4C cohorts|
|precision@10|0.1344|0.1380|0.1380|0.1610|0.1637|+18.6%|4C cohorts|
|recall@1|0.2106|0.2393|0.2393|0.2728|0.2873|+20.1%|4C cohorts|
|recall@5|0.3755|0.4002|0.4002|0.4671|0.4740|+18.4%|4C cohorts|
|recall@10|0.4524|0.4618|0.4618|0.5296|0.5376|+16.4%|4C cohorts|
|recall@20|0.5012|0.5012|0.5012|0.5820|0.5984|+19.4%|4C cohorts|
|Candidate R@20|0.5012|0.5012|0.5012|0.5820|0.5952|+18.8%|4C cohorts|
|Success@10|0.7002|0.7065|0.7065|0.7734|0.7884|+11.6%|4C cohorts|

|Domain|CPU|Fast|Balanced|Maximum|Paired gain vs fast [95% CI]|Holm p|
|---|---:|---:|---:|---:|---:|---:|
|fiqa|0.3493|0.3745|0.4615|0.4701|+0.0956 [+0.0790, +0.1135]|0.0003|
|nfcorpus|0.3246|0.3407|0.3759|0.3929|+0.0523 [+0.0353, +0.0688]|0.0003|
|pooled|0.4156|0.4426|0.5088|0.5228|+0.0802 [+0.0684, +0.0921]|0.0003|
|scifact|0.6566|0.6995|0.7542|0.7763|+0.0768 [+0.0512, +0.1038]|0.0003|
|Macro|0.4435|0.4716|0.5305|0.5465|—|—|

|Arm|Calls|Errors|p50 ms|p95 ms|p99 ms|Serial successes/s|
|---|---:|---:|---:|---:|---:|---:|
|cpu|1271|0|323.5|564.0|653.8|2.94|
|fast|1271|0|57.9|104.2|116.9|13.48|
|balanced|1271|0|34.5|44.3|52.7|31.43|
|maximum|1271|0|120.4|145.8|160.8|8.19|

![historical quality and latency](phase7-historical.svg)
