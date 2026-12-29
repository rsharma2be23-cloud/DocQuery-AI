# Phase 1 engineering log

## M1 — preserved baseline

Fetched origin/main at 93fb2f1d8ccb1c51b125a158ea3738015fbb94d9 with zero divergence. Detached worktree under .phase1/original. Retained the original .venv and untracked editor settings and project handoff. Audit covered Streamlit dispatch, FastAPI status scaffold, all Python services, tests and project notes. Key hazards were shared indexes, destructive rebuilds, unsafe pickle reads, positional IDs, lost scores, temporary names and underspecified cache keys.

B0 is the original Chroma similarity search alone. B1 is original dense 15 + BM25 15, RRF 60, cross-encoder on 20, final 5. B2 designates corrected and future optimized runs only. Original page splitting uses 400/50 tokens. FastEmbed all-MiniLM-L6-v2 uses batch 8, one thread. Reranker is ms-marco-MiniLM-L-6-v2. Generation and vision disabled for experiments. No paid inference authorized.

Windows, Ryzen 7 5800HS (16 logical processors), integrated Radeon and RTX 3050 Laptop detected. CPU-only, 15.4 GiB installed RAM, 4.9 GiB initially free, 149 GiB free on E. Python 3.12.4. Use PowerShell from a fresh checkout with uv and Python 3.12.

```powershell
git worktree add --detach .phase1/original 93fb2f1
$env:UV_CACHE_DIR="$PWD\.phase1\uv"
uv venv .phase1/env --python 3.12
$p="$PWD\.phase1\env\Scripts\python.exe"
uv pip install --python $p -r requirements-dev.in --torch-backend cpu
$env:HF_HOME="$PWD\.phase1\hf"
$env:FASTEMBED_CACHE_PATH="$PWD\.phase1\fastembed"
$env:TIKTOKEN_CACHE_DIR="$PWD\.phase1\tokens"
$env:PYTHON_DOTENV_DISABLED="1"
$env:OMP_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="2"
$env:TOKENIZERS_PARALLELISM="false"
$env:PYTEST_ADDOPTS="--basetemp=../pytest-$([guid]::NewGuid())"
Push-Location .phase1/original
& $p -m pytest -q tests
Pop-Location
Remove-Item Env:PYTEST_ADDOPTS
& $p evaluation/baseline.py .phase1/original
```

The original requirements remain in the worktree. The development input pins test tools. The baseline script is a one-process operational probe of parsing, splitting and lexical retrieval, separate from ranked B0/B1 experiments.

Original tests on the isolated probe environment (reranker mocked, sentence-transformers omitted during Torch download) passed 78/78 in 4.38 s with three UTC deprecation warnings. Initial 26 setup errors came from Windows denying the default pytest temp root. Use a fresh basetemp per invocation. One original sample run measured 28 pages, 111 chunks, parse 217.25 ms, split 213.32 ms, BM25 build 6.54 ms and first search 171.87 ms. Tokenizer cached. FastEmbed query produced 384 dimensions on CPU. Next work covers correctness, evaluation, datasets and profiling.

## M2a ? generation correctness

31 targeted tests passed. Bound schema, correction and comparison names as prompt data. Extraction keys include question and evidence, multi-document writes are disabled, partial summaries warn without caching and final generation failures return a controlled message.

## M2b ? session snapshots and retrieval

83 tests passed. Session state now switches only after a separate generation builds. The UI scopes vector, JSON lexical, image and derived caches per generation. Rebuild legacy pickle indexes from PDFs. Original names, content deduplication, per-document IDs, page spans, deterministic ties, Chroma distances, comparison backfill and failure notices covered. Offsets refer to normalized page text. No section inference when the parser lacks headings. Old generations remain on disk. No tenant authentication or retention service.

## M3 ? metrics and CPU freeze

Three metric tests passed including AP, nDCG, RR, precision and recall parity against ir_measures. CLI arithmetic fixture gave MAP@10 0.58333. Subjective scores require annotations. No judge or provider used. Full 150-package Windows CPU freeze in requirements-dev.txt passed uv pip check. Install that file instead of the .in input for exact reproduction. Local MLflow optional.

## M4 ? adapters and release checks

Five dataset/metric tests passed. Pinned full original suite rerun passed 78 in 11.71 s with a new sibling temp directory. BEIR archive input under ignored .phase1 from https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip. SciFact train 809 positive-label queries / 5,183 docs (SHA256 536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165). NFCorpus dev 324 / 3,633 (efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b). No test qrels opened. Keep original corpora local and follow upstream terms. These are separate external IR tasks, not project gold questions.

Run python -m evaluation prepare evaluation/configs/fixture.jsonl .phase1/fixture --version 1. Nine synthetic validation examples with local evidence in fixture_docs.json, zero human-reviewed. Target distribution totals 1,000. Project release builder checks connected document splits, token-set Jaccard >=0.9, provenance and evidence references. Release files are exclusive-create with integrity checks, not tamper-proof storage. Checkpoints reuse existing validated row files. New reviews require a new folder/version. See evaluation/reports/REVIEW.md. QASPER, SQuAD v2, HotpotQA and FinQA adapters checked on miniature input only. Local PDFs require user-supplied page quotes. No rights to redistribute external data assumed.

## M3 follow-up ? verified tracking

Installed requirements-tracking.txt separately in .phase1/tracking. MLflow rejected @ characters. Mapped them to _at_ only during logging. SQLite readback of map_at_10 was 0.5833333333333333. Run with MLFLOW_ENABLE_TELEMETRY=false and --track.

## M5 ? CPU benchmark

91 tests passed in 12.12 s in the full isolated environment. Ruff E9/F63/F7/F82 passed. BASELINE_REPORT.md and evaluation/reports/baseline.{json,csv} record timings and limitations. Eight SciFact train queries over 128 abstracts with 16 measured requests per variant. B0/B1/B2 mean 11.56/2470.62/2439.08 ms, nDCG@5 .9375/.8924/.8924. Synthetic lexical scaling through 100k completed. B2 reranking used about 99.4% of warm retrieval. No paid generation. Remaining work includes reviewed gold data, wider evaluation, dense scaling and live generation evaluation.

## M5 follow-up ? real PDF smoke

python -m evaluation.runners.smoke passed with cached CPU models and no hosted credentials. Two in-memory PDFs, a duplicate upload, two isolated collections, real Chroma and BM25, actual cross-encoder, original filenames and page citations. This exercises service boundaries independently of browser events.

## Handoff

See docs/PHASE_1_HANDOFF.md for the verification ledger and open work. GitHub Actions listed no push runs for the first seven milestones. No workflow files were present. Local tests and measured summaries are the verification evidence.

## Phase 2.1 CPU profile

9 tests passed. python -m evaluation.phase2.profile on 32 SciFact records reduced dense p95 from 13.58 to 8.72 ms over 24 lookups. Reused splitter p95 2.95 vs 3.07 ms. Explicit invalidation and generation paths protect index changes. Model factories serialize initialization. Existing original and corrected baselines remain unchanged.

## Phase 2.2 lexical search

14 tests passed after fixing the custom scorer nonoccurrence field and Windows mmap cleanup. Exact top-10 order matched reference on 24 SciFact train queries at all three sizes. 5,183-document p95 30.39 ms reference, 28.69 partial, 0.776 BM25S, 0.682 Numba. BM25S default avoids Numba cold start. Set RAG_LEXICAL=numba for warm throughput. Sparse arrays mmap at >=4096 records.

## Phase 2.3 branch dispatch

10 tests passed. Identical results for 48 paired queries per mode. p95 10.57 ms sequential, 10.14 ms threaded, 10.89 ms asyncio bridge. Selected thread by a small margin. Deadlines cancel queued work and discard late results. In-flight native calls finish on the bounded workers.

## Phase 2.4 CPU inference

5 tests passed. Exported local safetensors at opset 18 with dynamic axes and verified integer MatMuls. Fixed missing config revision and ragged candidate comparisons. On the eight-query development probe L2 INT8 p95 461 ms vs Torch L6 2530 ms with Recall@5 1 for both. Top-five overlap only 77.5%. Auto uses local L2 export if available, otherwise Torch. All backend and batch trials retained.

## Phase 2.5 chunking

11 tests and offline neural smoke passed. FastEmbed truncates to 256 including two special tokens. 81 distinct settings screened (256/384/512 capped to 254 content). Recursive lost 9,859 tokens in 98 of 180 chunks. Sentence 224/10% lost zero, retained the synthetic tail fact and matched lexical recall@5 .875. No hosted generation. Hierarchy expands same-page parents within budget, cross-page neighbors deferred.

## Phase 2.6 CPU embedding models

Recovered the interrupted encoder and all five local model caches. Restored Python 3.12.4 and reused the installed packages. The 128-abstract SciFact train probe completed all five model trials and two additional MiniLM batch/thread trials. All seven kept Recall@5 and Recall@10 at 1.0 on original questions. MiniLM 4/2 reached 6.28 ms p95, 21.75 embeddings/s and a 312 MiB peak working set, versus 9.27 ms, 13.74/s and 387 MiB for MiniLM 8/1. MiniLM kept 1.0 paraphrase nDCG@10. BGE-base and E5-base reached 1.0 original nDCG@10 with lower paraphrase scores and higher latency. Selected MiniLM 4/2 as the efficient default. The original MiniLM Chroma collection remains readable. Other encoders use separate collections and model-specific prefixes. Reports are in evaluation/reports/phase2/embed-*.json and local vector checkpoints in .phase1/phase2.

Verified push `a7de1bdda5645519bb355da7d59cedb77b103e1b`. GitHub returned zero push runs and zero commit status entries. Nine encoder, tokenizer and integration tests passed after selecting the default, followed by the offline PDF smoke.

## Phase 2.7 deterministic context

Six paired configurations completed with zero failures on eight SciFact train queries. Contextual BM25 alone improved fused nDCG@10 from .9042 to .9167 at equal Recall@5 .875. Reranking reached nDCG@10 .9813 and Recall@5 1.0 with and without contextual indexes. Measured p95 rose from 493.45 to 653.35 ms with context and reranking, so the application retains plain search text as its default. Forty-three of 128 abstracts received a dense prefix. The 85 abstracts already over budget under the controlled one-abstract workload received no dense prefix. Every returned citation retained its original abstract. Sixteen focused tests passed.

Verified push `ea4b402c683572d8318628e7daa19783ad5a6819`. GitHub returned zero push runs and zero commit status entries.

## Phase 2.8 vector index

The Chroma 1.5.9 collection configuration API round-tripped HNSW settings. Two focused tests passed. Staged probes covered 1,000 SciFact abstracts, 30 queries, three distances, six search breadth values, three construction breadths, three neighbor degrees and depths 5, 10 and 30 where specified. At depth 10 defaults achieved 1.000 exact ANN overlap, .850 evidence Recall@5, .8049 nDCG@10 and .798 ms native search p95. Lowering ef_search to 16 or 32 reduced exact overlap to .9567 or .9833, respectively. Ef_search 64 retained 1.000 overlap at .800 ms. The best lower-construction trial measured .772 ms with the same ranking metrics and slower insertion, so retained Chroma defaults. Pure ANN latency excludes query encoding. All 15 configurations and per-query outcomes are preserved.

Verified push `e8acc90b44a587511e38bb9d418da6359e225cc6`. GitHub returned zero push runs and zero commit status entries.

## Phase 2.9 fusion, caches and incremental indexing

Weighted RRF, min-max normalized score fusion, query-dependent weighting, damping, within-document deduplication and token-Jaccard MMR are available on the application path. Streamlit sends its previous completed snapshot to ingestion. Rebuilds reuse matching parsed evidence and model-revision/input-aligned vectors, publish a new private Chroma and BM25 generation only after both builds complete, and exclude removed chunks. Exact retrieval and pair caches are bounded and scoped by generation, with a 15-minute TTL. Exact caching is on by default for immutable generations. Semantic reuse remains opt-in. Existing scoped summary and extraction caches remain in place.

On 128 abstracts, 1%, 5%, 10% and 25% replacements reused 127, 122, 115 and 96 vectors, reducing build time by factors of 18.35, 11.57, 6.63 and 3.63. BM25 is rebuilt to maintain corpus-wide score statistics. The exact repeat workload measured 663.53 ms uncached and .193 ms warm p95 with identical returned IDs. There were 17 exact hits and eight compulsory misses. The real PDF smoke verified cross-generation reuse, document removal, old index isolation and citations.

Verified push `ecfc93a58324480ee421963c67bff24a41d51b24`. GitHub returned zero push runs and zero commit status entries.

## Phase 2.10 automated optimization and final application check

Four screening trials and 12 Optuna trials completed, with five Pareto points. The SQLite checkpoint is .phase1/phase2/optuna-v1.sqlite. A resume command recognized the completed report. The search used 16 SciFact train tuning queries and 13 held development queries with disjoint judged evidence. A separate 30-query NFCorpus dev confirmation protected against promoting a configuration that only performed well on SciFact. The five-candidate selection improved held SciFact p95 from 632.26 to 206.39 ms and nDCG@10 from .8124 to .8278, but lost 1.87 points of Recall@5 and 2.42 points of nDCG@10 in independent confirmation. The application defaults therefore retain equal RRF and the 20-candidate L2 INT8 reranker where local artifacts are available.

Paired against Phase 1 B2 on the original 128-abstract light workload, uncached application p95 fell from 2,699.64 to 782.27 ms, throughput rose from .410 to 1.602 requests/s, and peak process working set fell from about 1,033 to 652 MiB. Recall@5 stayed 1.0000 and nDCG@5 rose from .8924 to .9352. There were zero reported failures in 16 measured requests. All 117 tests passed with one Chroma legacy embedding configuration deprecation warning. Ruff's E9/F63/F7/F82 checks, the offline PDF smoke and SVG parsing passed. The original baseline reports and frozen datasets remain intact.

Verified push `0c38190f199d1884cd9c642a4a83c50c7fe12746`. GitHub returned zero push runs and zero commit status entries. See the Phase 2 handoff and retrieval optimization report for reproduction, promotion criteria and unresolved evaluation limits.

### Phase 3 / freeze development partitions and audit NFCorpus regressions

Verified Phase 2 tip 841cb5b. Three split/dataset tests passed. Full SciFact train and NFCorpus dev hashes match the Phase 1 ledger. Connected positive documents kept together. After normalized deduplication, SciFact has 439 fit, 186 validation and 182 held queries. All 323 distinct NFCorpus dev questions remain external. Largest prior nDCG@10 loss was .5143 on PLAIN-440 with unchanged reciprocal rank. Local experiment checkpoints live under .phase1/phase3.

### Phase 3 / add offline evidence previews and verbatim claim checks

While the expanded baseline indexes build, the Evidence mode now extracts source sentences, checks source identity and renders them as plain text. Seven UI and injection checks passed. The five-case synthetic probe answered both supported requests, abstained on three and rejected eight altered or unauthorized claims. The duplicate fixture fell from 33 to 7 content tokens. These are extractive checks, not semantic entailment or hosted generation measurements.

### Phase 3A / expanded baselines

Recovered both complete generations and 2,260 deployed/balanced records at verified bc6efe9. Split signatures verified. Six split and retrieval tests passed. With Phase 2 offline settings, RAG_CACHE=off and RAG_RANKER=L2-int8, run evaluation.phase3.baseline for missing historical records only, then evaluation.phase3.measure for held and external single branches, RRF and the validation depth probe. Empty responses count as failures. SciFact held 175 recorded 31,215,640 ms in the original deployed run. Preserve it and show sensitivity separately.

### Phase 3A / opt-in routing

Verified baseline push 462fa4dfda301ed9e4b2c655762d8aa50546fc60. On 186 validation queries depth 10 reached .5982 nDCG@10 vs .5949 for depth 20 but lost .0215 Recall@10. Use 10 selectively, retain 20 for difficult queries and probe 30 for correction. Run evaluation.phase3.train once on fit, then evaluation.phase3.routes with the same offline settings. Local coefficients stay under .phase1. Both controllers completed 505 queries each with zero failures. Thirteen focused tests passed. Defaults unchanged.

### Phase 3A / decision

Verified routing push 54bc8393f6908d9f03d8f0794ce2f3dc9a9228b8. [Full benchmark tables and reproduction](PHASE_3A.md). The learned policy improved SciFact nDCG but reduced Recall@10 on both datasets and regressed on 35 of 88 external bypasses. Retain Phase 2. Offline CPU and depth controls completed. All 122 tests passed with one Chroma deprecation warning. Ruff E9/F63/F7/F82 passed. Final test splits untouched.

### Phase 3B / grouped ranking

Verified 7a943151b69dc07a54c9ffb81f6c376698b97b78. Mined 1,618 unjudged hard negatives and matched random controls for 439 fit queries. LightGBM trained 48 trees on 391 groups. Selective top-six reranking achieved 11.01 external QPS but lost .0512 nDCG against deployed INT8. Keep it offline. Three targeted tests passed. Models and request checkpoints remain under .phase1/phase3.

### Phase 3B / fit projection

Verified d5ec04b7f0dac6751bcabefb3aa075cc7cc6708b. Two resume and version tests passed. [Training and generalization](PHASE_3B_HANDOFF.md) document the negative result. Keep the original encoder. Private checkpoints include the optimizer and epoch histories.

### Phase 3C / evidence sufficiency

Verified cd430b99b7d41d51eb3412ad71535cda0df077db. Thirteen targeted tests passed. Run evaluation.phase3.calibration for nine model/calibration combinations on disjoint evidence documents. Validation selected the Platt-scaled heuristic (.26/.71). Its external challenge precision was .500 at .631 coverage, so the adaptive evidence_search gate remains opt-in. The model JSON stays private.

### Phase 3C / scoped verification

Verified b79e679b37f8c29fcbb0c797a57debd9774ceab9. Evidence previews bind the session allowlist, stable evidence ID, document name, page and exact source sentence. Ambiguous sources, unsupported units, missing claims and detected conflicts fail closed. Twenty focused tests passed. Calculations support narrowly specified sums and means with cited operands. The unrelated local layout experiment remains unstaged.

### Phase 3C / local generation and entailment

Verified c711958fe176f9734d5177850efe7f755024d869. CPU-only FLAN-T5-small answered 21/24, with no output accepted verbatim. Strict correctness 2/24, supplementary short-answer correctness 10/24. All 16 guarded answers came from extraction, with two irrelevant answers. MobileBERT MNLI got 8/12. Neither neural model was promoted. Two accounting tests and Ruff E9/F63/F7/F82 passed after binding the timed generator explicitly.

### Phase 3C / application verification

Verified abfb443506169af1b69022f4dc8aa1117c5a4b9a. First generated-PDF smoke exposed a wrong-subject passage when only South was authorized for a North question. Preview now checks named subjects and requested measurements. All ten checks passed on rerun including both policies. Confidence alone would have accepted all five prompts. Full offline regression passed 147 tests, zero failed or skipped, one Chroma deprecation warning. Ruff E9/F63/F7/F82 passed. Frozen tests were not evaluated.

### Phase 3B and 3C / handoff

Verified 1133f3aa78b9c032498f37a3f81db7e1e8761900. [Phase 3B](PHASE_3B_HANDOFF.md) and [Phase 3C](PHASE_3C_HANDOFF.md) contain results, limitations, recovery commands and verified history. Preserve Phase 2 retrieval defaults. Use verified Evidence previews. Keep the calibrated gate opt-in and both local neural probes offline. No Phase 3D work started.

### Phase 3D / corrective evidence

HotpotQA validation sample (24) gained .0208 supporting document recall, with no gains in full two-hop coverage or exact-span correctness. The explicit bridge fixture recovered both facts in two supplemental searches. Keep RAG_CORRECTIVE opt-in. Twenty-two focused tests passed. The 3C tip before this milestone was ab7d79bdf63b33ed54ff0aefa940ee7c1666be3d.

### Phase 3E / layout and table evidence

Verified corrective milestone 2ea2aff8fce7886fe08826bb3b7c39eb63d4074f. Auto layout recovered 9/9 cells, 7/7 fixture calculations and the figure caption. PyMuPDF OCR with pinned English data read the scanned fixture at 0 CER and WER. FinQA dev arithmetic passed 9/9 cases with mapped operands. Nine targeted tests and Ruff passed. The default parser remains light. The earlier local table report is preserved.

### Phase 3D and 3E / generation and graph ablations

Verified a094d1c382834d4ef5a2d545de36d12e785bb51b. Applying the same subject checks to both corrective arms gave 27.1% vs 29.2% supporting-document recall on HotpotQA. Complete support stayed at 3/24. The FLAN paired context arm reduced input tokens 39.8% and lowered correctness from 6/24 to 3/24. The title-link graph improved raw retrieval recall at five from .8542 to .9167, on the same 24 questions. Both experiments stay offline. Twenty-one focused tests passed.

### Phase 3D and 3E / handoff

Verified 386c1390cf83b38ca1f8fde4e83e6756b1b59f7f. Final regression passed 153 tests with zero failures or skips and one legacy Chroma warning. Offline PDF smoke, Ruff, report JSON and handoff links passed. See [Phase 3D](PHASE_3D_HANDOFF.md) and [Phase 3E](PHASE_3E_HANDOFF.md) for reproduction and deployment limits.

### Phase 4A / authenticated API and persistent jobs

Recovered verified 91e30b962cee8d4ffdd929c0a10365c8646bb0c4. Added workspace authentication, isolated SQLite uploads and job state, atomic index publication, deadlines, cancellation, verified evidence endpoints and consent controls. Twelve focused tests passed. The real offline API smoke answered three PDFs, restored a stopped-state copy and verified deletion. Concurrency 1/2/4/8 incurred zero errors across 48 uncached retrieval requests. See evaluation/reports/phase4-api.json.

### Phase 4B / CI recovery and runtime instrumentation

Verified API 7c9b02be75d0df034c3ad5c3da9bd326c8717d83 and initial container/CI dddff12e827c39d4a9c22f20393811190d9dca9b. Run 52524448110 built the image. Offline tests initially required a missing model tokenizer and parity dependency. The health probe also encountered a startup connection reset. Added an explicit CI tokenizer fixture, parity dependencies and retry-all-errors for health. Added scoped evidence lookup, phase timers and provider stream verification with a simulated quota test.

### Phase 4B / validated runtime and observability

Verified f0ae85994ea6cf3f3410f1342d63accb1393a50e. GitHub run 52525111569 passed both offline regression and the container build/health/restart smoke. The follow-up upgraded FastEmbed and Pillow. Six MiniLM vectors at the same revision matched within 2.24e-8, and the real PDF API workflow still passed. OSV flagged outstanding advisories in three runtime packages, with no newer PyPI release for those pins. Keep deployment private pending remediation. MLflow local run edd83811ab14486aa338ba1928489f93 recorded the 48-request API workload. Ten focused tests passed after updating the snapshot fixture for parser checkpoints.

### Phase 4A and 4B / handoff

Verified 323674dd445b373a463aed732c7cb57c2b59b111. GitHub run 52525994407 passed 46 offline checks and verified an uploaded PDF persisted after Docker restart. Final local regression passed 160 tests with zero failures and skips, and Ruff passed. The current runtime audit and API benchmark are linked from [Phase 4B](PHASE_4B_HANDOFF.md). See [Phase 4A](PHASE_4A_HANDOFF.md) for API and workspace recovery. No paid service or public deployment was used.
