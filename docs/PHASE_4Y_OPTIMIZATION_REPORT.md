# Phase 4Y optimization report

The default CPU service now reads a compact, generation-scoped document view for retrieval. The optional CUDA profile accelerates L4 reranking on an RTX 3050. A second opt-in setting accommodates short bursts while preserving a hard admission cap. Phase 4Y cost ₹0. Training and evaluation used development data and public model weights. Repository settings for private deployment still apply. [Handoff](PHASE_4Y_HANDOFF.md) · [Research matrix](PHASE_4Y_RESEARCH_MATRIX.md) · [JSON results](../evaluation/reports/phase4y/)

## Matched comparisons

“—” means unavailable under the stated workload. Phase 1 and Phase 2 historical results used different fixtures. The Phase 4X column includes reruns of its configuration on the new fixtures, as identified below. Improvements are relative to the immediately preceding measured control.

|Metric|Original baseline|Phase 4X|Phase 4Y|Absolute improvement|Relative improvement|Workload|Validation status|
|---|---:|---:|---:|---:|---:|---:|---|---|
|Exact cache-hit p95|—|196.53 ms|16.01 ms|180.52 ms lower|91.9% lower|10k passages, four clients, CPU L2 both sides|Default view, identical passage orders|
|Uncached p95, one client|—|403.74 ms|359.81 ms|43.93 ms lower|10.9% lower|10k passages, CPU L2, only view changed|Default view|
|Uncached p95, one client|—|253.32 ms|67.61 ms|185.71 ms lower|73.3% lower|10k passages, L4, shared compact view, DirectML to CUDA|Opt-in GPU, identical passage orders|
|Uncached goodput, four clients|—|5.25/s|31.36/s|26.11/s higher|497% higher|Same L4 comparison, 32 successful requests per arm|Opt-in GPU|
|16-client HTTP 429 rate|—|—|89.8% → 0%|89.8 points lower|100% lower|4Y CUDA queue ablation, 384 attempts per arm|Opt-in 12 waiting slots|
|16-client median successful goodput|—|—|21.53/s → 30.17/s|8.64/s higher|40.1% higher|Same queue ablation, three trials per arm|Opt-in, burst result|
|Candidate nDCG@10|—|.3086|.3296|+.0210|+6.8%|323 NFCorpus queries, exact dense + BM25S control vs dense + SPLADE|Offline, paired 95% CI [.0081, .0334]|
|Retrieved-context raw exact match|—|—|11/36 → 15/36|+4 answers|+36.4%|4Y Qwen 0.5B vs 1.5B, identical contexts|Offline, four known negatives falsely answered in both|

Sources for serving results [CPU full view](../evaluation/reports/phase4y/http-cpu-10000.json), [CPU compact view](../evaluation/reports/phase4y/http-view-10000.json), [DirectML](../evaluation/reports/phase4y/http-dml-10000.json), [CUDA](../evaluation/reports/phase4y/http-cuda-10000.json), [admission](../evaluation/reports/phase4y/admission-10000.json).

## Retrieval diagnosis and candidate coverage

On matched 48-query slices, the top 20 contained zero positives for 16 nutrition and 10 science questions. A further one and two questions, respectively, lost every positive during reranking. Nutrition had 11 queries with no shared whitespace token with any positive, 17 with a first match beyond word 128 in at least one positive document and 28 short queries. These are overlapping indicators of vocabulary mismatch, truncation and ambiguity. Dense-only and lexical-only hits occurred in both domains. Prior HotpotQA retrieval found one support on all 24 cases and all supports in the first five on 13. These are development diagnostics. Mean nutrition pair compute was 335 ms versus 3.8 ms for query encoding in the short timing trace. [Diagnostic slices and stage timings](../evaluation/reports/phase4y/diagnosis.json) · [Multi-hop controls](../evaluation/reports/phase4x/bridges.json)

|Development slice|Shipped pool Recall@20|Wide Recall@10|Wide Recall@20|Wide Recall@50|Wide Recall@100|
|---|---:|---:|---:|---:|---:|
|NFCorpus|.162|.112|.170|.239|.283|
|SciFact|.785|.660|.826|.875|.896|

Recall averages the fraction of each query's positive documents retrieved. The wide run changes branch depth before fusion. Pool recall bounds what a perfect final ranker can recover from those candidates.

|NFCorpus method|Recall@20|MRR@10|nDCG@10|Branch and fusion p95|
|---|---:|---:|---:|---:|
|Dense + BM25S|.1829|.5097|.3086|4.87 ms|
|Wider with agreement weighting|.1866|.5170|.3133|4.96 ms|
|FP32 SPLADE|.1662|.5337|.3188|24.23 ms|
|Dense + SPLADE|.1940|.5321|.3296|28.53 ms|
|Dense + BM25S + SPLADE|.1947|.5257|.3280|28.76 ms|
|Wider with agreement weighting and SPLADE|.1959|.5216|.3295|28.87 ms|

The FP32 inverted index stored 232,496 postings in 1.98 MB for 3,633 passages. Encoding took 403 s, or 9.01 passages/s. Query scoring touches selected postings. On FiQA's 64 queries and 5,334 passages, exact agreement fusion improved .4795 → .5323 nDCG@10, CI [.0292, .0789]. With live Chroma, Recall@20 changes were +.0022 nutrition and −.0054 science, with both intervals crossing zero, and branch latency increased. Agreement fusion remains opt-in. The SPLADE gain applies to one full development corpus and costs roughly 24 ms per query. [Nutrition](../evaluation/reports/phase4y/pool-nfcorpus.json) · [Finance](../evaluation/reports/phase4y/pool-finance.json) · [Science](../evaluation/reports/phase4y/pool-scifact.json) · [Live Chroma](../evaluation/reports/phase4y/agreement.json)

![Candidate retrieval accuracy and latency](phase4y-candidates.svg)

## Embedding training and transfer

SciFact fit and NFCorpus train supplied mined pairs. Each arm updated 3,548,928 parameters in the final two MiniLM transformer blocks over 32 steps, with the lower blocks and token embeddings frozen. There were 128 pairs per arm. The mixed arms used 64 from each corpus, masked known in-batch positives and used teacher-filtered weak negatives. Distillation added a soft pairwise teacher target. The comparable frozen encoder used the same 128-token budget. Each panel held 48 queries and included all positives plus hashed distractors.

|Encoder|Science nDCG@10|Nutrition nDCG@10|Finance nDCG@10|Optimizer wall time|
|---|---:|---:|---:|---:|
|Production MiniLM|.7610|.3847|.7652|—|
|GTE-small INT8|.8144|.4241|.7230|—|
|MiniLM FP32, frozen|.7600|.3825|.7843|—|
|Science only|.7674|.3696|.7761|2.37 s|
|Mixed|.7703|.3838|.7813|2.26 s|
|Mixed + distillation|.7699|.3838|.7813|2.29 s|

Science-only mean epoch loss fell .395 → .263. Mixed nDCG deltas against frozen FP32 were +.0103 science (95% CI [−.0116, .0353]), +.0013 nutrition ([−.0249, .0239]) and −.0030 finance ([−.0070, −.0003]). Mixed nutrition Recall@20 improved .2081 → .2133. Timing excludes mining and evaluation. Peak Torch training allocation reached 394 MB and process peak working set reached 1.72 GB. Changed-layer safetensors were 14.20 MB. GTE and trained encoders stay experimental due to transfer results. [Curves, model bytes, seeds, throughput and full metrics](../evaluation/reports/phase4y/encoder.json)

## Ranking and CUDA validation

Precomputing normalized 127-token representations with signed-byte storage and scoring them with segmented MaxSim reached p95 of 5.08–7.04 ms for the candidate union. Each slice used identical top-20 pools across the participating rankers. Two nutrition pools with different archived candidates were excluded. The token index occupied 8.24–9.74 MB and took 11.4–14.7 s to encode, depending on the slice. Compared with L2, nDCG rose .532 → .575 on science, .343 → .367 on nutrition and .481 → .510 on finance, with all intervals crossing zero. Science Recall@10 fell .0208. The score-gap cascade sent 152 of 158 queries to L4, which erased its tail-latency benefit. [Ranker ablation](../evaluation/reports/phase4y/late.json) · [Finance](../evaluation/reports/phase4y/late-finance.json)

|Matched slice|Queries|L4 nDCG@10, both engines|DirectML p95|CUDA p95|Same top result|Top-ten set overlap|
|---|---:|---:|---:|---:|---:|---:|
|Science|48|.6053|270.59 ms|56.28 ms|48/48|100%|
|Nutrition|48|.3367|267.50 ms|42.43 ms|47/48|100%|
|Finance|64|.4968|326.37 ms|38.59 ms|64/64|99.84%|

The three-slice comparison uses archived DirectML timings. The 10k HTTP rerun controls for serving code, generation and query set. CUDA and DirectML returned identical evidence orders across all successful requests at 1, 2, 4 and 8 clients. CUDA peak allocated memory was 164 MB in the ranking comparison and 265 MB in the original 10k HTTP trial. Process peak was 1.60 GB at four clients. CUDA model setup took 7.47 s and the next cold request 1.31 s. DirectML setup took 2.09 s and the next cold request 2.63 s. The CUDA initialization-failure test verifies fallback to L2 INT8, and the API retains its degraded retrieval path if prediction fails. [Ranking parity](../evaluation/reports/phase4y/gpu.json) · [HTTP CUDA](../evaluation/reports/phase4y/http-cuda-10000.json)

![Ranker accuracy and latency](phase4y-ranking.svg)

## HTTP saturation and index scale

The 10k loopback fixture uses real development passages in 16 synthetic volumes. Both engines were measured with four workers and the same four-slot waiting queue. At eight clients all 32 requests succeeded. L4 CUDA achieved 30.13 requests/s at 271 ms successful p95 versus DirectML's 5.25 requests/s at 1,638 ms. At 16 clients the default queue rejected 24/32 CPU and DirectML attempts and 23/32 CUDA attempts. Successful p95 and all-attempt p95 are separate in the JSON. The compact view matched baseline passage-order digests at both 1k and 10k. At 10k, four-client average uncached snapshot load fell from 74.05 to 0.29 ms.

Three matched pairs of 128-attempt closed-loop trials then varied only waiting capacity on CUDA. There were four active workers, 16 clients, 16 warmed questions and caching disabled. Twelve waiting slots served all 384 attempts with identical full payloads. Four waiting slots served 39 and returned 345 HTTP 429 responses. Median successful p95 rose from 422 to 533 ms, median mean queue time rose from 112 to 362 ms, and median goodput improved 40.1%. Torch peak reserved memory was 239 MB in both arms. The larger queue trades longer waits for admission of a bounded burst. The tests ran for seconds within the unchanged per-workspace request limit. Sustained service beyond that window remains unmeasured. [Queue trials](../evaluation/reports/phase4y/admission-10000.json)

|FAISS vectors|Build|Append 100|ANN p95|Exact top-ten overlap|Dense + L2 p95|
|---:|---:|---:|---:|---:|---:|
|1k|.045 s|5.06 ms|.067 ms|98.8%|332 ms|
|10k|.563 s|8.24 ms|.129 ms|89.7%|320 ms|
|50k|2.974 s|9.03 ms|.151 ms|83.1%|377 ms|
|100k|6.003 s|8.99 ms|.179 ms|71.6%|354 ms|

FAISS uses HNSW16 with fixed construction/search effort and two threads. The first 10k vectors are real and higher counts include perturbed copies. Index size at 100k was 168 MB. Actual 10k HTTP store construction with cached vectors, lexical index and snapshot took 14.26 s for 215.66 MB. The 10k incremental trial reused all 10,000 vectors and embedded 16 additions, yet building the replacement dense generation took 13.25 s. The 1k write-batch ablation had warm-up confounding. Default Chroma storage and write batch stay in service. [Scale](../evaluation/reports/phase4y/hnsw100000.json) · [Store](../evaluation/reports/phase4y/store10000.json) · [Incremental build](../evaluation/reports/phase4y/updates10000.json)

## Evidence-grounded generation and selective prediction

The local Qwen benchmark uses 24 HotpotQA development prompts, eight answerable generated PDF fields and four missing-field questions. It evaluates oracle and retrieved contexts, constrained JSON, citation validation and a template-specific extractive fallback. The 1.5B raw decoder improved exact match from 14/36 to 17/36 with oracle evidence and from 11/36 to 15/36 with retrieved evidence. Retrieved generation p95 rose from 1.40 to 2.40 s. Median first-token latency rose from 794 to 1,302 ms. All four known negatives drew raw answers in both models. Among 24 Hotpot questions the larger model answered nine exactly with oracle evidence and seven with retrieved evidence.

|Retrieved 1.5B workflow|Exact / 36|Answerable coverage|Risk among answers|
|---|---:|---:|---:|
|Raw generation|15|100%|58.3%|
|Verified generation|10|34.4%|45.5%|
|Verification + field fallback|17|56.3%|27.8%|
|Field extraction alone|12|25%|0%|

The assisted workflow caught all four known missing fields. Citation precision rose .590 → .786 and completeness .375 → .667, while citation recall fell .411 → .393. Token F1 fell .524 → .494. The unsupported-claim proxy fell .861 → .333. The assisted system answered 13 of 32 answerable questions correctly versus 15 raw. Its 17 exact results include four correct abstentions. Source agreement uses annotated article IDs and exact normalized answers as proxies. The evaluator has no human entailment judgments. The PDF fallback is specific to the generated template. These results keep local generation experimental. [QA results including domain slices, coverage, citations and timing](../evaluation/reports/phase4y/qa.json)

The confidence model predicts top-result relevance. SciFact fit trained the logistic model and separate science validation fit Platt calibration. Over 182 held science queries, evidence features raised AUROC .672 → .848 and reduced Brier .243 → .162. On 323 nutrition queries, AUROC fell .758 → .718 and Brier worsened .216 → .238. At the .8 threshold it accepted 23.6% of science cases with 2.3% risk, and 9.3% of nutrition cases with 13.3% risk. The low coverage and calibration shift rule out enabling this gate. [Calibration and risk–coverage curves](../evaluation/reports/phase4y/confidence.json)

## Limits and résumé candidates

Paired intervals resample query positions 2,000 times with seed 43. Intervals are exploratory, with no adjustment for multiple comparisons or correlated queries. The panels and transfer sets are development data, including previously observed FiQA. Latency samples are short, local and sensitive to thermal and background load. The JSON files retain status codes, trial-level measurements, and rejected arms. Frozen Phase 4C data was preserved.

- Reduced exact-cache-hit p95 by **91.9%** on a 10,000-passage FastAPI retrieval workload while preserving passage order across paired runs. [Before](../evaluation/reports/phase4y/http-cpu-10000.json) · [After](../evaluation/reports/phase4y/http-view-10000.json)
- Integrated an opt-in CUDA FP16 ranker with CPU fallback. Cut single-client p95 **253 → 68 ms** and increased four-client goodput **5.25 → 31.36 requests/s** on the same 10k fixture and L4 model. [DirectML](../evaluation/reports/phase4y/http-dml-10000.json) · [CUDA](../evaluation/reports/phase4y/http-cuda-10000.json)
- Evaluated bounded admission at 16 clients. Expanded waiting capacity raised accepted requests **39/384 → 384/384** with matched payloads and **40.1%** higher median successful throughput in short bursts. [Admission trials](../evaluation/reports/phase4y/admission-10000.json)
- Built a **232,496-posting**, 1.98 MB FP32 SPLADE index. Dense–sparse fusion improved NFCorpus development nDCG@10 by **.0210** over dense + BM25S, 95% CI [.0081, .0334]. [Candidate ablations](../evaluation/reports/phase4y/pool-nfcorpus.json)
- Fine-tuned **3.55 million transformer parameters** on local CUDA and evaluated single-domain, mixed and distilled models across three development domains. Science-only training loss fell **.395 → .263**. [Training ledger](../evaluation/reports/phase4y/encoder.json)
- Benchmarked a **100,000-vector** HNSW stress index at **.18 ms** ANN p95 and measured the decline to **71.6%** exact top-ten overlap. [Scale results](../evaluation/reports/phase4y/hnsw100000.json)
- Compared two fully local Qwen sizes with oracle and retrieved evidence. The 1.5B model improved raw retrieved exact match **11/36 → 15/36**, while a verification and fallback arm caught all four missing fields at **56.3%** answerable coverage. [QA ablations](../evaluation/reports/phase4y/qa.json)
