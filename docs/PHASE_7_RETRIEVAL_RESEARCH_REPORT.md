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
