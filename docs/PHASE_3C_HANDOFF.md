# Phase 3C · evidence, calibration and answer verification

Use Streamlit **Evidence** for scoped plain-text passages. The default path checks the identity, page, original name and text of each claim, rejects suspicious instructions and ambiguous evidence, and requires coverage of compared documents. The calibrated policy remains experimental because validation precision did not transfer. Hosted Ask, Compare, summary and extraction flows have no new correctness guarantee. No hosted call or paid compute was used.

## Evidence sufficiency

The proxy label means at least one judged relevant document occurs in the five supplied passages. Scientific relevance alone cannot establish that every part of a question is answerable. A missing judgment can also hide real support. The classifier sees returned scores, margins, entropy, branch agreement, overlap, entities, question length and required document coverage. No ID or judgment enters its input vector. The benchmark has no explicit multi-document requirement, so the last feature stays constant. Missing required documents force abstention in the app.

SciFact train uses the frozen Phase 3A partitions. Connected validation positives are divided by component hash into calibration and selection. Assign unjudged documents by ID hash, filter cached deployed results to each partition and backfill from RRF. Assert disjoint evidence IDs across all four SciFact groups. External NFCorpus dev stays independent. For each positive context add a challenge example by removing all known support and backfilling. Counts below include these paired examples, which are correlated.

|Partition|Contexts|Positive|
|---|---:|---:|
|Fit|802|363|
|Calibration|145|67|
|Selection|194|86|
|Held|348|166|
|External|529|206|

Fit standardized logistic regression (C .3) and 40 depth-five random forest trees (seed 43, minimum leaf eight). Compare a fixed heuristic weighting best lexical coverage .45, agreement .25 and dense similarity .30. Fit Platt on probability logits or clipped isotonic interpolation on calibration only. Validate exported numerical predictors against scikit-learn. Choose lowest selection Brier before examining held outcomes. The private artifact uses schema evidence-v1 and hash b075ff47438213e1bc2718cc433161add6d99a60139acc10c16aeda4396525dd.

|Classifier|Calibration|Selection Brier|Held Brier / ECE|External Brier / ECE|
|---|---|---:|---:|---:|
|Heuristic|None|.1710|.1943 / .1524|.2319 / .1520|
|Heuristic|Platt|.1509|.1817 / .1195|.3260 / .3249|
|Heuristic|Isotonic|.1556|.1879 / .1239|.3559 / .3610|
|Logistic|None|.1703|.1855 / .0734|.1981 / .0258|
|Logistic|Platt|.1819|.1861 / .0819|.2108 / .1045|
|Logistic|Isotonic|.1777|.1970 / .1067|.2200 / .1436|
|Forest|None|.1583|.1713 / .0654|.2028 / .0667|
|Forest|Platt|.1572|.1753 / .0946|.2194 / .1376|
|Forest|Isotonic|.1847|.2009 / .1501|.2521 / .2136|

The selected Platt heuristic uses slope 2.01038 and intercept .86068. On selection, choose the lowest answer cutoff reaching .90 precision with ≥10 accepts and the highest abstain cutoff with ≤.10 positive fraction among ≥10 abstentions. Below .26 abstain, .26 to below .71 qualify the passages, and at least .71 allow answering subject to verification. Missing model yields a qualified preview. Retrieval degradation prevents an unqualified answer.

|Context|Precision|Recall|F1|AUROC|AUPRC|False accept|False reject|Answer|Qualify|Abstain|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Held challenge|.8381|.5301|.6494|.8309|.8081|.0934|.4699|.3017|.5920|.1063|
|External challenge|.5000|.8107|.6185|.7141|.6147|.5170|.1893|.6314|.2325|.1361|
|Held retrieved only|.9670|.5301|.6848|.7688|.9673|.1875|.4699|.5000|.4670|.0330|
|External retrieved only|.7455|.8107|.7767|.7194|.8017|.4872|.1893|.6935|.1950|.1115|

Only automatic answers count as accepts. False rejection includes qualifications. AUPRC uses average precision. ECE uses ten fixed-width probability bins. [Complete metrics and partition fingerprints](../evaluation/reports/phase3/calibration.json) include the .50 comparisons. [Held reliability and risk by coverage](../evaluation/reports/phase3/reliability-held.svg) and [external curves](../evaluation/reports/phase3/reliability-external.svg) compare calibrators on the selected heuristic. The forest and logistic alternatives generalized better on different metrics. Selecting again on external outcomes would compromise the comparison.

## Actual generation and deterministic controls

[24 synthetic questions](../evaluation/phase3/workloads.py) use fixed authorized contexts, covering facts, numbers, multi-document questions, missing answers and attacks. There are 14 answerable and 10 negative cases. Greedy quantized Xenova FLAN-T5-small decoded up to 64 tokens on CPU. Labels E1, E2 map to stable document, page and evidence identifiers. One invalid or incomplete response permits one replacement by verified extraction. Zero model outputs passed intact. All 16 guarded answers came from extraction. The matching extraction and guarded scores therefore do not demonstrate improved neural generation. No human judgments or simulated outputs enter the figures.

|Measure|Raw strict|Raw short spans¹|Extraction|Guarded|
|---|---:|---:|---:|---:|
|Correct including abstentions|2/24|10/24|22/24|22/24|
|Answer coverage|21/24|21/24|16/24|16/24|
|Supported claims|0/21|8/21|19/19|19/19|
|Unsupported fraction|1.000|.619|0|0|
|Citation precision|0/2|1/2|19/19|19/19|
|Citation completeness|0/21|1/21|19/19|19/19|
|Numerical accuracy|0/9|4/9|11/11|11/11|
|Detected contradiction|1/21|1/21|0/19|0/19|
|Abstention precision / recall / F1|.667 / .200 / .308|.667 / .200 / .308|1 / .800 / .889|1 / .800 / .889|

The primary rubric requires exact source sentences after case and terminal punctuation normalization. Correctness requires the full expected set, while faithfulness checks literal passage support independently of relevance. A nonempty malformed line counts as an attempted claim. Empty outputs count as abstentions. Citation metrics count parsed trailing references. Contradiction detection uses matched wording with changed numbers, units or polarity and will miss paraphrases. Numerical accuracy requires a supported numeric claim. These figures are literal checks on a small synthetic set, unsuitable as production accuracy estimates.

¹ [Post-hoc short-answer analysis](../evaluation/reports/phase3/short-answers.json) credits exact annotated spans in single-support questions, allowing a unit given in the question. Added after inspecting raw answers and kept separate. [Raw responses and verification records](../evaluation/reports/phase3/generation.json) preserve failures. The model gave the distractor's 900 samples for Orion, invented a funder and repeated an incorrect unit. Verification p95 including fallback selection was .431 ms, extraction .210 ms and generation 597.9 ms. Overall peak working set was about 398 MiB.

Quantized Xenova MobileBERT MNLI classified 8 of 12 annotated sentence pairs correctly at 10.0 ms p95. It recognized 2/4 entailments, 3/4 contradictions and 3/4 neutral pairs. It accepted a change from mg to kg. Keep it offline. This separate semantic probe does not label generated answers.

## Application checks and limits

Two faithful but irrelevant passages answered the cost and mortality questions in the original extraction run. Later UI checks require the requested measurement and named subjects. The first PDF smoke also found a South passage offered for North when only South was authorized. The corrected [PDF smoke](../evaluation/reports/phase3/preview.json) passed ten checks using three generated PDFs, both default and adaptive retrieval, and a restricted scope. Confidence alone accepted all five prompts. In each mode verification allowed two answers and rejected three. This is a regression fixture developed during integration. The original 24-case evaluation remains unchanged.

The preview verifies source identity and returns exact passages. Decimal rounding uses half-up rounding within unchanged wording and units, with one restoration of original precision. Sums and means require named, distinct operands in the supported sentence pattern with matching verbs and units. For example, use `sum North and South` with passages such as “North produced 12 units.” Each operand retains a citation. Ambiguity leads to abstention. These rules have limited linguistic coverage. Capitalization can overconstrain selection. The injection filter is heuristic. The session allowlist is an application check and supplies no tenant isolation. Existing PDF layout and table drafts in the working tree were excluded from commits.

## Reproduction and recovery

Use [Phase 2 offline settings](PHASE_2_HANDOFF.md), requirements-phase3.txt and [Phase 3A](PHASE_3A.md) cached development runs. [Phase 3B](PHASE_3B_HANDOFF.md) covers learning to rank and embedding training. The public models are pinned by revision and per-file SHA-256 in [local_models.py](../evaluation/phase3/local_models.py). On a fresh machine only, use `& $p -m evaluation.phase3.local_models --download` for the public files. Model inference stays local.

```powershell
& $p -m evaluation.phase3.calibration
& $p -m evaluation.phase3.local_models
& $p -m evaluation.phase3.reliability
& $p -m evaluation.phase3.short_answers
& $p -m evaluation.phase3.preview
& $p -m pytest -q tests
& $p -m ruff check --select E9,F63,F7,F82 backend frontend tests evaluation
```

Generated outputs resume by prompt and revision. Existing published generation results stay fixed. Repeated results go to .phase1/phase3/generation-resume.json. The short-answer audit reads the primary published run. Calibration uses saved retrieval outcomes. Keep weights, vectors, per-request caches and temporary PDFs under .phase1. To exercise the opt-in Streamlit path set `RAG_EVIDENCE_POLICY=calibrated` and `RAG_EVIDENCE_ROUTER=rule` or `learned` before starting Streamlit and selecting Evidence. Learned routing requires the Phase 3A policy file.

## Verified GitHub milestones

Every implementation push was checked against origin/main immediately. Full offline regression after integration passed 147 tests, 0 failed and 0 skipped. Chroma emitted one legacy embedding configuration deprecation warning. Ruff E9/F63/F7/F82 passed. The first smoke failed as documented above and passed after correction. The working tree included pre-existing local drafts during testing. No frozen evaluation split was used.

|Commit|Milestone|
|---|---|
|7a943151b69dc07a54c9ffb81f6c376698b97b78|3A decision and timing investigation|
|d5ec04b7f0dac6751bcabefb3aa075cc7cc6708b|Mining and LambdaMART|
|cd430b99b7d41d51eb3412ad71535cda0df077db|Contrastive projection and independent comparison|
|b79e679b37f8c29fcbb0c797a57debd9774ceab9|Calibration and adaptive gate|
|c711958fe176f9734d5177850efe7f755024d869|Scoped claim verification and UI|
|abfb443506169af1b69022f4dc8aa1117c5a4b9a|Local generation and entailment|
|1133f3aa78b9c032498f37a3f81db7e1e8761900|Subject and measurement checks with PDF smoke|
