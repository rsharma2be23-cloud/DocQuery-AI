# Phase 7 · Retrieval quality

[Research matrix](PHASE_7_RESEARCH_MATRIX.md) · [Preregistration](PHASE_7_CHECKPOINT.md) · [Reproduce](PHASE_7_REPRODUCTION.md) · [Machine-readable results](../evaluation/reports/phase7/)

## Question and protocol

Can a local, bounded profile improve retrieval over the optional L4 CUDA pipeline without changing the fast service? The unit is one unique document per rank. Full public corpora keep the distractors. Judgments are incomplete. A zero score can mean unjudged. A retrieval gain does not establish better answers, citations or security.

* Historical comparison uses the 1,271 previously disclosed Phase 4C questions. Diagnostic use and final regression only. No selection on their judgments.
* Development uses 64 unique queries each from the existing SciFact validation group and NFCorpus external group. The next 32 per domain calibrate transfer. SHA-256 of the string query ID orders each group. This is query separation. Eight SciFact and 326 NFCorpus positive documents appear in both groups. The two groups cannot establish unseen-article generalization. [SciFact](../evaluation/reports/phase7/split-scifact.json) · [NFCorpus](../evaluation/reports/phase7/split-nfcorpus.json)
* Public confirmation reserves ArguAna and SCIDOCS, 100 hash-ordered positive-judged queries apiece. Corpus-only indexing preceded the freeze. No changes to ranking after opening these labels. Equal confirmation sample sizes make pooled and domain macro averages coincide. Public benchmarks have upstream exposure. No project-specific human gold was collected.
* Linear graded DCG uses a logarithmic discount and the full ideal denominator. Recall, precision and reciprocal rank binarize positive grades. AP@20 divides the sum of precisions at relevant hits by all known positives. MAP here means **truncated MAP@20**. Query success means at least one positive. The oracle sorts known candidates by the judgments after search and cannot run in the application.
* Paired query bootstrap, 2,000 replicates, seed 43. Secondary profile tests use two-sided paired sign randomization with 10,000 draws and Holm correction within each comparison family. Development intervals are exploratory after selection. Repeated documents and related queries limit query-level independence. No experiment used dataset names, expected answers or document identifiers as ranking features.
* Precision and runtime are local to the workload. Exact branch arrays use stable row-order ties, FP16 CUDA model inference and FP32 vectors unless an arm specifies a different backend. Timings for development include overlapping jobs. Some are sums of separately timed stages or rerank-only costs. Index figures distinguish array storage from complete persisted directories. Process peak working set and Torch allocated bytes exclude system-wide memory and some driver allocations.

## A · Where the original pipeline lost relevance

Replaying the archived L4 ordering gives .4426 nDCG@10. A perfect sort of its candidates yields an **oracle ceiling of .5970**. Of the .5574 gap to one, .4030 arose before reranking and .1544 remained inside the candidate set. At least one relevant document appeared for 75.3% of questions. Mean candidate recall was .5012. Dense and lexical branches uniquely recovered .851 and .301 relevant documents per question, respectively. Fusion dropped .152 relevant documents per question. Exact top-15 neighbor overlap was 98.89%.

|Wider exact RRF pool|10|20|50|100|200|500|
|---|---:|---:|---:|---:|---:|---:|
|Recall|.4459|.5058|.5870|.6459|.7084|.7840|
|Oracle nDCG@10|.5282|.6020|.6905|.7504|.8083|.8717|
|Oracle MRR = hit rate|.6924|.7577|.8308|.8749|.9095|.9426|

The wider replay uses exact dense search, deeper branches and rank fusion. It is a diagnostic counterfactual. The archived default draws up to 15 from each branch before the 20-document cutoff. Technical symbols, short questions, long positives, absent title delimiters and lexical mismatch are observable proxies. A short query need not be ambiguous. Word count cannot prove tokenizer truncation. These whole-document labels do not identify where a PDF chunk lost evidence. [Attribution by domain](../evaluation/reports/phase7/diagnosis.json) · [Per-query code](../evaluation/phase7/diagnosis.py)

## B–D · Candidate coverage and reranking

The [development ledger](../evaluation/reports/phase7/development.json) joins 182 comparisons by query ID. It includes domain and pooled means, paired deltas against Granite on the matching prefix and cost scopes. B through F files retain individual query scores. Pilot sizes and full runs differ. The original development proxy uses exact MiniLM vectors and RRF, so it cannot stand in for the Chroma application.

|Development arm, 64 queries per domain|SciFact nDCG@10|NFCorpus nDCG@10|SciFact R@20|NFCorpus R@20|
|---|---:|---:|---:|---:|
|MiniLM dense|.6513|.2563|.7474|.2165|
|Whitespace Okapi|.6225|.1913|.7839|.1467|
|Technical BM25, k1 .9 and b .4|.7244|.2115|.8385|.1549|
|Character 3–4 grams|.5739|.2248|.8724|.2182|
|BGE small ONNX|.7684|.2762|.9219|.2133|
|E5 small v2|.6805|.2689|.8828|.2167|
|E5 base v2|.7288|.2799|.8906|.2171|
|SPLADE++ FP32|.6229|.2709|.7839|.2177|
|Granite R2|.7871|.3010|.8906|.2565|
|Granite + technical lexical (.5)|.7862|.3103|.9531|.2602|
|Granite + feedback + technical lexical (.35)|.7929|.3246|.9375|.2652|

SPLADE used precomputed nonzero document vectors. It recovered 14 unique NFCorpus positives at 20 across the seven-branch overlap audit, versus zero on SciFact. This is a count of query-document pairs. Its full SciFact index took 783 seconds of accumulated block time. Granite took 84 seconds there and 65.6 on NFCorpus. SPLADE added some domain coverage but its three-way mix dropped SciFact to .7591. Weighted RRF, percentile ranks, adaptive lexical scores and adding E5 did not consistently outperform a simpler mixture. [Unique contributions](../evaluation/reports/phase7/unique-nfcorpus.json) · [Sparse index](../evaluation/reports/phase7/B-scifact-splade.json)

**Why reranking regressed.** On SciFact, L4 reordering 50 Granite hits displaced 13 relevant first results while gaining three. NFCorpus gained more relevant first results than it lost, yet lost .609 relevant documents per query from the top ten while adding .500. A cross-encoder can prefer a narrow local match over the first stage’s stronger ordering. The data show displacement, without isolating a causal model feature. This motivates retaining a first-stage prior and testing depth, consistent with [research on scaling reranker inference](https://arxiv.org/abs/2411.11767). [Stage deltas](../evaluation/reports/phase7/rerank-loss.json)

|Shared Granite pool|Queries per domain|SciFact nDCG@10|NFCorpus nDCG@10|
|---|---:|---:|---:|
|L4 top 50|64|.7044|.2941|
|L4 top 50 with .65 prior|64|.7882|.3286|
|Ettin 150M top 20|64|.7669|.2856|
|Ettin 150M with .65 prior|64|.8004|.3177|
|Selective Ettin, skip on normalized gap >.15|64|.7991|.3126|
|BGE base teacher top 20|24|.7384|.2628|
|L2 / L6 INT8 top 20|12|.7501 / .7448|.2856 / .2948|
|Ettin 32M top 20|12|.7354|.2291|
|Precomputed MaxSim top 20|12|.6978|.3132|
|L4 top 200|8|.6667|.1958|

ColBERT uses the small AnswerAI model with query and document markers, punctuation filtering, bounded token lists and signed-byte compression. Its NFCorpus pilot stored 224 distinct candidate documents in 2,398,656 vector bytes after 10.55 seconds of encoding. The restricted index assumes those candidates are already cached. Cold misses would cost more. The 200-pair and teacher pilots are screening evidence only. [MaxSim](../evaluation/reports/phase7/C-nfcorpus-granite-late-20-12.json) · [Depth sweep](../evaluation/reports/phase7/C-nfcorpus-granite-L4-cuda-200-8.json)

**Representations.** Parent MaxP deduplication tested fixed 90-word windows with stride 70, sentence windows, adjacent semantic grouping, title repetition and full-document blending. The semantic variant averaged up to three adjacent E5 windows at cosine ≥.85 and scored .7094/.2783 against .6805/.2689 for full E5. These gains did not close the gap to Granite. Local Qwen generation produced hypothetical text for retrieval only. On the first 24 questions per domain, HyDE recovered three of seven NFCorpus misses of the original proxy versus two for Granite. On all 64, HyDE reached .7924/.3050, Query2doc .7906/.3076 and generated text plus centroid feedback .7918/.3041. HyDE p95 exceeded two seconds in development, and its pooled delta interval against Granite included zero. Prefer centroid feedback for the next comparison. [Hard queries](../evaluation/reports/phase7/D-nfcorpus-hyde.json) · [Extended run](../evaluation/reports/phase7/F-nfcorpus-hyde.json)

## E · Training and ranking supervision

The prior MiniLM experiment optimized training loss without reliable transfer. This time the starting point was the stronger Granite representation. A trainable nonlinear rank-32 residual projection adapted frozen vectors. We trained the embedding head only. MiniLM L4 also received a separate genuine top-block, pooler and classifier fine-tune. No weights are distributed.

* Mine only train rows using dense and lexical neighbors. Remove known positives, normalized development/calibration evidence and duplicate queries. Require an L4 positive margin above .5. This reduces false-negative risk but cannot eliminate it. The single-domain run uses 96 SciFact examples. Mixed runs use 48 SciFact plus 48 FiQA. [Mining receipt](../evaluation/reports/phase7/mining.json)
* Each adapter changed 49,152 parameters. Single-domain reached .7893/.3056, mixed .7931/.3118, hard negatives .7944/.3095, teacher-margin distillation .7933/.3076. Hard negatives led NFCorpus recall@20 at .2616 among those four. The E run batches query encoding. F replays single-query encoding and NumPy projection. Small numerical differences affect borderline ranks.
* Pairwise logistic L4 training changed 1,922,658 values. First and last minibatch losses were .529 and .105, yet top-50 nDCG moved only from .7044/.2941 to .7048/.2938. Reject this replacement. Development-only supervised fusion used logistic pair loss weighted by the absolute DCG change of swapping candidates at their starting ranks. Training on one development domain and scoring the other gave .7871/.3166 with all five features and .7890/.3203 without sparse scores. This is a fixed swap-weight objective. [Training curves](../evaluation/reports/phase7/train-ranknet.json) · [Feature ablations](../evaluation/reports/phase7/ltr.json)

## F · Selection before confirmation

[Shortlist](../evaluation/reports/phase7/shortlist.json) · [Calibration](../evaluation/reports/phase7/calibration.json) · [Committed freeze](https://github.com/rsharma2be23-cloud/DocQuery-AI/commit/6ff27ab10c64e61a6cc9dc0d5ee1960de1b4e2f8)

The grid considered 12 first stages plus 48 pool, depth and score-share combinations. We advanced the top two first stages and the best variant per pool and reranker. A finalist had to match the bare Granite calibration mean and stay within .02 of it on each domain. Development score decided order. The calibration veto was specified in code before viewing the calibration results. It is a selection heuristic, separate from the preregistered independent promotion test.

|Configuration|Development pooled|SciFact calibration|NFCorpus calibration|Decision|
|---|---:|---:|---:|---|
|Granite|.5441|.7386|.2880|Balanced fallback|
|Hard-negative adapter + hybrid + .15 Ettin|.5634|.7185|.3096|SciFact loss .020075, narrowly outside tolerance|
|Hybrid + .15 L4, 50 pairs|.5628|.7256|.3046|Maximum profile|
|Granite + .35 Ettin, 20 pairs|.5591|.7736|.3009|Passed calibration, lower development score|

The top two differed by .0006 on development. The labels describe the intended resource profiles, without implying an independently demonstrated quality order. On the 128 development queries the selected maximum improved over Granite by .0188, exploratory paired 95% CI [.0018, .0366]. Its 27 wins, 73 ties and 28 losses illustrate the role of gain magnitude. The search across configurations makes this interval unsuitable as confirmation evidence.

**Frozen profiles**

* **Fast** is the original MiniLM document encoder and Chroma, whitespace Okapi, 15 per branch, RRF60 and 20 L4 CUDA candidates. The default CPU control uses L2 INT8. No service settings changed.
* **Balanced** is exact cosine over normalized Granite English R2 vectors. The same 512-token cap and CLS pooling apply to queries and indexed texts. The bare ablation aliases this run.
* **Maximum** adds an .8 query / .2 top-three centroid feedback vector. Normalize original and feedback scores over each top 200, weight them 1 and .6, divide by 1.6, then add .35 times normalized technical BM25. Normalize the resulting top 50 again and blend 85% of that prior with 15% of the min–max L4 logits. The hybrid ablation stops before reranking. Exact matrices fit in memory for these corpora. No trained adapters, generated text or public judgments are needed to operate either profile.

Published development scores beyond a pool's actual length describe the exhausted list. Do not interpret Recall@500 on a 20-result list as a 500-candidate search. Only diagnosis and full-depth branches support depth attribution. Timings labelled replay use the cost of all computed pairs even when ranking only a prefix.

## G · Independent project confirmation

**The maximum profile passed the preregistered gate. Balanced is the lower-cost choice.** On 200 public queries, maximum gained .0974 nDCG@10 over fast L4, paired 95% CI [.0634, .1314], paired standardized effect .394. There were 92 wins, 72 ties and 36 losses. The two-sided Holm-adjusted randomization p-value was .0005. The maximum profile's advantage over balanced was inconclusive, CI [−.0078, .0217]. Balanced used 42.9 ms p95 versus 157.8 ms for maximum. Neither result warrants replacing the CPU default. [Profile metrics, tests and gate](../evaluation/reports/phase7/confirmation.json) · [Paired component analysis](../evaluation/reports/phase7/ablation.json)

|Frozen arm|ArguAna nDCG@10|SCIDOCS nDCG@10|Pooled nDCG@10|Recall@10|Candidate R@20|p95 ms|
|---|---:|---:|---:|---:|---:|---:|
|CPU L2|.2293|.1603|.1948|.3155|.5533|552.4|
|Fast L4|.4455|.1648|.3052|.4545|.5533|98.8|
|Balanced, Granite|.5558|.2370|.3964|.5433|.6415|42.9|
|Hybrid, no reranker|.5672|.2347|.4009|.5375|.6438|50.0|
|Maximum|.5747|.2305|.4026|.5505|.6438|157.8|

Five distinct arms completed 1,000 searches with zero recorded failures. The bare alias reused balanced. The table reports whole retrieval calls after one warmup, batch size one query, without HTTP, generation, PDF ingestion or user concurrency. Maximum peaked at 447,761,920 Torch-allocated GPU bytes on ArguAna. Load time, process working set, per-index size and local throughput are in the individual G receipts. These are bounded exact indexes. Performance beyond this scale is unknown.

Most of the observed gain came from switching to Granite and exact search. Their effects are confounded here. Adding lexical and feedback signals to balanced gave +.0046, interval [−.0074, .0173]. Adding 50-pair reranking to the hybrid gave +.0016, interval [−.0083, .0119]. Maximum led on ArguAna. Its SCIDOCS score trailed balanced by .0065. Counterarguments can share many words with arguments, and related-paper relevance is incompletely judged. These are potential error mechanisms. This evaluation cannot establish intent from a low score.

**Leakage and scope.** ArguAna has 8,674 documents, 1,406 eligible queries, 100 sampled positives and 53 repeated normalized document texts. SCIDOCS has 25,657 documents, 1,000 eligible queries, 491 sampled positives and one repeated normalized document text. The audit found no exact normalized query overlap with training, development, calibration or Phase 4C, and no exact overlap with selected training document texts. One ArguAna document and 11 SCIDOCS documents matched normalized historical texts. One ArguAna query repeated. Removing the later occurrence only for sensitivity yielded a 199-query gain of .0986 [.0640, .1332]. This audit does not exclude paraphrases, alternate editions or training by upstream model authors.

All 89 ArguAna query IDs present as corpus IDs were excluded after search from every primary arm. Self-matches can consume one candidate slot, so the effective returned depth can be 19 at 20. No label-dependent backfilling, corpus filtering or domain routing occurred. The original 200 remain in the denominator. Results describe project-reserved public subsets, without a claim of model-level blindness, a full leaderboard run, or human-reviewed PDF quality. [Overlap audit](../evaluation/reports/phase7/audit.json) · [ArguAna](../evaluation/reports/phase7/split-arguana.json) · [SCIDOCS](../evaluation/reports/phase7/split-scidocs.json)

## Historical regression and remaining headroom

[Full comparison tables and Pareto charts](PHASE_7_RESULTS.md) · [Historical paired results](../evaluation/reports/phase7/historical.json)

Across the same 1,271 disclosed queries the frozen maximum profile reached **.5228 nDCG@10** versus .4426 for Phase 4C CUDA, an 18.1% relative gain. The paired difference was +.0802 [.0684, .0921], standardized effect .372, with 519 wins, 580 ties and 172 losses. Gains were +.0768 on SciFact, +.0523 on NFCorpus and +.0956 on FiQA. Balanced scored .5088. The maximum profile’s unweighted domain average was .5465. Its candidate recall@20 rose from .5012 to .5952 and its final Recall@20 was .5984 because reranking could promote documents from positions 21–50.

The .60 nDCG@10 target remains unmet on the comparable pooled benchmark. Maximum nDCG@1 .5118, MRR@10 .6068 and Recall@10 .5376 also fell below their stretch ranges. The scorer has no access to relevance labels. There is no evidence of a gain in citation accuracy, answer reliability, multilingual performance or burst capacity. The 1,271-query comparison uses prior CPU and fast measurements. The timing differences there should not be quoted as matched speedups.

Future work could test longer context for arguments, alternative learned sparse expansion for medical vocabulary and graded supervision for scientific similarity. It needs new development cohorts and a fresh confirmation set. Both public samples used here are now disclosed. No post-confirmation adjustments were made to the frozen ranking code.

## H · Local integration

Both profiles are available via the [trusted local PDF command](PHASE_7_HANDOFF.md). The production API and Streamlit defaults are unchanged. The private integration check indexed two distinct synthetic documents plus a duplicate, retained four unique hits and returned the correct page for each profile. The full regression suite passed 218 tests, with the existing Starlette and Chroma deprecation warnings. The CPU API demo also passed. [PDF checks](../evaluation/reports/phase7/pdf-integration.json) · [Verification](../evaluation/reports/phase7/verification.json) · [Architecture](ARCHITECTURE.md)
