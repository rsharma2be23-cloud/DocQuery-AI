# Phase 1 CPU baseline

**Decision** — Keep the dense baseline in the next experiment. The two hybrid runs achieved the same measured ranking quality and their latency intervals overlap. This small development probe cannot establish a speedup or a general advantage for any method.

## Paired retrieval results

SciFact train, 128 abstracts, eight unique queries, one cold query and one additional warm-up followed by two measured passes (16 requests per row). Seed 412. All known positives for the sampled queries were retained, then random distractors filled the subset. One title plus abstract per indexed item. This is an easier workload than full-corpus search. Quality uses the first measured pass, binary relevance and cutoff five. No test judgments or generated answers were used.

| Pipeline | Recall@1 | Recall@5 | nDCG@5 | First retrieval ms | Warm mean ms (95% interval) | p50 ms | p95 ms | Requests/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 original dense | .750 | 1 | .9375 | 15.0 | 11.56 (11.22–11.96) | 11.52 | 12.96 | 86.17 |
| B1 original hybrid | .625 | 1 | .8924 | 10144.9 | 2470.62 (2377.83–2556.39) | 2512.22 | 2650.82 | .405 |
| B2 corrected hybrid | .625 | 1 | .8924 | 10013.4 | 2439.08 (2334.51–2525.58) | 2469.67 | 2699.60 | .410 |

B0 and B1 ran against detached 93fb2f1. B2 used cd6f27a, with correctness changes and the original tuning. Both cross-encoder runs improved nDCG@5 by .0174 relative to their own fused order. Candidate recall was 1. Dense neighbor overlap with exhaustive squared L2 was 1 at each branch's depth (5 for B0 and 15 for hybrid). Precision@5 was .25 throughout. No metric above returned depth is reported.

First retrieval includes lazy reranker loading but follows indexing with downloaded weights cached. Warm intervals are percentile bootstrap estimates on the mean (500 resamples of individual timings). Repeated requests are correlated. Intervals describe timing variation on this run only. Throughput includes context and citation assembly, excludes generation and offline metric calculation. The 48 measured requests completed without surfaced failures. The harness aborts on hard errors or reported degraded retrieval. No timeout policy was exercised. No token count, generation quality, provider latency or monetary savings estimate is available.

## Profile and bottlenecks

- In B2, mean reranking took 2425.03 ms of 2439.08 ms, about 99.4%. Dense lookup including query encoding took 12.95 ms, of which 6.19 ms was encoding. BM25 took .84 ms, fusion .04 ms. Context and citation formatting each averaged below .03 ms. B1 reranking averaged 2457.16 ms. Test a smaller candidate budget and selective reranking against more development queries before changing defaults.
- B2 vector construction took 9893.68 ms including 9671.35 ms embedding. Residual 222.33 ms includes wrapper and storage overhead. BM25 persistence took 7.10 ms. Vector throughput was about 12.94 documents/s. Warm BM25 scorer object reuse was 16/16 for both hybrids.
- Process peak working sets were about 381, 1034 and 1033 MiB for B0, B1 and B2. Index directories measured 2.70, 3.18 and 3.21 MB while open. CPU utilization in JSON uses psutil process percentages, where 100% means one logical processor. Timings include profiling overhead. The laptop was not reserved exclusively for benchmarking.
- Separate original sample PDF probe in the full environment measured 28 pages in 204.93 ms (136.6 pages/s), 111 chunks in 227.19 ms (488.6 chunks/s), BM25 build 15.37 ms and first lexical query 56.01 ms. Single observation with cached tokenizer. This PDF was excluded from SciFact scores.

## Synthetic lexical scaling

Fresh process per size, 16 independent tokens per chunk sampled from 1,024 topics, 10 chunks per document, one warm-up and 20 distinct one-token searches. Each run used corrected JSON persistence. No embedding, Chroma or neural reranking in this scaling series.

| Chunks | Mean ms | p95 ms | Peak process MB | Index MB |
|---:|---:|---:|---:|---:|
| 1,000 | .58 | .61 | 41.1 | .38 |
| 10,000 | 4.01 | 7.37 | 66.0 | 3.83 |
| 50,000 | 16.46 | 18.40 | 175.5 | 19.23 |
| 100,000 | 34.02 | 37.85 | 313.1 | 38.49 |

The scorer touches the corpus on each query. Full-length text and vector memory will differ. Build times are single observations and include filesystem noise. Do not extrapolate these synthetic figures to production.

## Reproduction

See [setup and input checksums](docs/ENGINEERING_PROGRESS.md). Use the development freeze, CPU wheels, Python 3.12.4 and a clean worktree. Place the approved BEIR SciFact archive in .phase1/scifact.zip. Cache FastEmbed qdrant/all-MiniLM-L6-v2-onnx revision d13954661f83248295ba75c1ed411eef3b7b936e and cross-encoder/ms-marco-MiniLM-L-6-v2 revision 233902d25c440f23af6f7d6e94d2946bac0bee0a before offline runs. Default model loaders otherwise resolve their current snapshots. The benchmark does not call a generation API.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:PYTHONHASHSEED="0"
$env:ANONYMIZED_TELEMETRY="False"
git worktree add --detach .phase1/corrected cd6f27a
foreach ($v in "B0","B1","B2") {
  $root = if ($v -eq "B2") { ".phase1/corrected" } else { ".phase1/original" }
  & $p -m evaluation benchmark $v --root $root --archive .phase1/scifact.zip --out .phase1/scifact-$v.json
}
foreach ($n in 1000,10000,50000,100000) {
  if (!(Test-Path ".phase1/scale-$n.json")) {
    & $p -m evaluation scale $n --out .phase1/scale-$n.json
  }
}
& $p -m evaluation report .phase1 .phase1/reproduced
```

The CLI supports light, standard and full profiles targeting 128/1,000/5,183 documents and 8/30/100 queries with 2/3/5 repeats. Known positives can expand a subset. Use a separate output per configuration. Completed matching benchmark files are reused. Interrupted variants restart. Index scratch folders remain under the archive directory to avoid Windows file-lock cleanup hazards. Use ignored storage. The report command expects the three SciFact runs and four lexical sizes.

[JSON with manifests, stage timings and intervals](evaluation/reports/baseline.json) · [CSV summary](evaluation/reports/baseline.csv)
