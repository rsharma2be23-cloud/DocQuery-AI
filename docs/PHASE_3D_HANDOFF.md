# Phase 3D · Corrective retrieval and context compression

Streamlit Evidence can use corrective retrieval with `RAG_CORRECTIVE=on`. The standard verified preview is the default. Enable calibrated thresholds separately with `RAG_EVIDENCE_POLICY=calibrated`. Phase 3C measured 50% independent challenge precision for that gate.

## Retrieval and evidence handling

- Supported simple questions use the initial retrieval result. A qualified, insufficient or explicitly decomposed request can trigger correction. A calibrated abstention is final.
- Split up to three explicit clauses on semicolons or an interrogative conjunction. A literal `{previous}` clause can use a name extracted from a verified “named” or “called” statement. Trace data records the dependency and evidence IDs. Multi-step previews show each covered step with its sources.
- Try expanded hybrid, normalized lexical and dense-only searches. Missing comparison documents can receive scoped dense lookups. Merge candidates by RRF without discarding earlier passages. Recheck selected claims against the collected sources before rendering.
- Correction admits four supplemental searches, at most ten returned hits per general search and three per scoped lookup. A general search asks for up to 24 dense and 22 lexical candidates. The two-second deadline begins after initial retrieval. A timed-out native request can finish in the background. One worker slot bounds outstanding correction work. Deterministic correction makes zero model calls.
- Compression ranks whole verified sentences and allocates context across steps. It drops same-document duplicates and closely overlapping sentences when numerical values, units, polarity and capitalized entities match. MMR runs in expanded retrieval before sentence selection. Source IDs and the original words survive. The 450-token ceiling includes citations. Set `RAG_CORRECTIVE_TOKENS` below that ceiling for a smaller budget. A missing step causes abstention.

## Real multi-hop validation

The development sample uses the first 24 rows of HotpotQA distractor validation and 239 pooled article titles. Gold article titles provide document-level support judgments. The pass criterion for an answer requires all gold documents and the annotated answer span. This proxy does not judge reasoning quality, sentence-level completeness or semantic equivalence. Both arms use three-claim selection with subject and measurement checks. The benchmark forces the corrective decision for every query to measure supplemental work. Application gating can skip it.

|Metric|Single query|Corrective|
|---|---:|---:|
|Supporting document Recall@5 and @10|.2708|.2917|
|MRR@10|.3889|.4028|
|nDCG@10|.2877|.3005|
|Complete supporting documents|3/24|3/24|
|Complete support plus answer span|1/24|1/24|
|Abstentions|14/24|13/24|
|Mean supplemental searches|0|1.67|
|Warm uncached p95|212.9 ms|309.4 ms|

The baseline and corrective arms share each query's initial request. Memory peaked at about 677 MiB. The preliminary raw extraction comparison remains in the first corrective Git milestone. The current report uses the same stricter subject checks for both arms. In the explicit bridge fixture, single-query selection recovered zero of two facts. Correction recovered both in two searches, with latency rising from 28.4 to 50.1 ms. It used 28 evidence tokens from a 65-token initial context. This single fixture measures recovery mechanics. The 24-query sample measures independent outcomes. The latter did not improve complete support or correctness. [Per-question data](../evaluation/reports/phase3/corrective.json)

## Paired local generation

FLAN-T5-small used the same 24 synthetic questions as Phase 3C. The new prompt asks for a short answer and a trailing citation. Each context was expanded with a fixed synthetic distractor. The compressed arm uses extractive selection. Both arms ran the quantized CPU model with at most 64 generated tokens. Evaluation uses annotated exact spans and full sentences. Multi-document cases require both supporting sentences.

|Measure|Grounded full context|Grounded compressed|
|---|---:|---:|
|Input tokens|2,682|1,615|
|Gold passages retained|100%|100%|
|Correct including abstentions|6/24|3/24|
|Answer coverage|19/24|17/24|
|Unsupported among answers|15/19|14/17|
|Correct citations among emitted citations|0/5|0/6|
|Answers with complete citations|0|0|
|Generation p95|69.5 ms|65.5 ms|
|Compression p95|0|.81 ms|

The compression ablation saved 39.8% of input tokens with a drop in answer accuracy. Phase 3C's original FLAN run scored 10/24 under its post-hoc short-span rubric and its deterministic extraction scored 22/24. Those rows use the earlier prompt and contexts. On the bridge fixture, the single-query and recovered contexts both decoded only an evidence label. Verification rejected both, and deterministic correction still recovered the two source sentences. The generation experiments peaked near 391 MiB and stay offline. [Actual model output](../evaluation/reports/phase3/grounded-generation.json) · [Phase 3C baseline](PHASE_3C_HANDOFF.md)

The cache held the FLAN weights, MobileBERT, retrieval encoders and a Mixtral tokenizer. It had no Mixtral weights, local Ollama executable or verified hosted allowance. No second large generator was downloaded. Automatic model-assisted decomposition, arbitrary implicit hops and a complete end-to-end semantic answer benchmark remain open. The explicit bridge fixture exercises one supported dependency pattern.

## Reproduce

Load the [Phase 2 CPU environment](PHASE_2_HANDOFF.md) and use requirements-phase3.txt. The private development data and downloaded model files stay in .phase1. The public dataset API query uses validation, offset 0 and length 24. Validate the rows against the fingerprint in the report. Models are pinned and verified by the [offline loader](../evaluation/phase3/local_models.py).

```powershell
curl.exe -fLsS 'https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa&config=distractor&split=validation&offset=0&length=24' -o .phase1/phase3/hotpot-dev24.json
$env:RAG_CACHE = "off"
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase3.local_models
& $p -m evaluation.phase3.correction_bench
& $p -m evaluation.phase3.grounded_bench
& $p -m pytest -q tests/test_corrective.py tests/test_verification.py tests/test_branches.py
```

Retrieval benchmarks build isolated indexes. Local decode records resume by prompt and model revision. First corrective milestone `2ea2aff8fce7886fe08826bb3b7c39eb63d4074f` passed 22 focused tests. The stricter subject checks, generation and graph milestone `386c1390cf83b38ca1f8fde4e83e6756b1b59f7f` passed 21 focused tests. Each hash was independently verified on origin/main. [Final regression and layout handoff](PHASE_3E_HANDOFF.md)
