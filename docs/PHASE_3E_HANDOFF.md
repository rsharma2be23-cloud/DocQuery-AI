# Phase 3E · PDF layout, OCR, table QA and figure evidence

The default PyMuPDF light path remains available. Set `RAG_PDF=auto` before building a collection to use layout evidence on complex pages. Use `layout` to process every page with the layout path. Set `RAG_OCR=on` with offline Tesseract language data to process image-only pages. In Evidence mode, select the relevant PDFs and ask for an exact table column. For example, use `difference Accuracy for Atlas vs Vega`, `max Accuracy`, `sum Latency`, `mean Latency` or `percent change Latency for Nova vs Atlas`. Percent change uses the second row as the denominator. Raw percentage differences use percentage points. Each returned operand has a stable cell ID, source document, page and bounding box in metadata.

## Ingestion and application

- Auto processing checks column positions, repeated margins, captions, scans and drawing density. Layout reconstructs block paragraphs and removes recurring margin text. It uses line positions when PyMuPDF groups two columns in a single block. Heading inference complements the document outline. Dehyphenation is a lowercase line-break heuristic.
- OCR uses PyMuPDF's integration with Tesseract, 200 DPI and a configurable language. Missing OCR adds a page warning. Mixed searchable and scanned pages can produce a partial snapshot with warnings. Ingestion publishes after both indexes succeed. The incremental profile includes parsing and OCR options, and prior warning records follow reused documents.
- Table rows keep headers, values, caption, document name, page, original cell coordinates and a table ID. Arithmetic uses decimal values and checks complete row sets, exact column identity, duplicate rows, operand labels and unit equality. Ambiguous or incomplete computations abstain. Compact single-row Markdown representations enter both indexes.
- Figure captions enter the indexes as exact text. Captions link to the page region and nearest image bounds when present. Vector drawings use the caption region as their anchor. This is caption-based retrieval. Figure understanding from pixels was unmeasured.
- Document selection scopes previews, comparisons and generation inputs. Topic-specific Summarize requests return verified passages. Evidence follow-ups use the previous user question as retrieval context, then select against the current wording. Hosted extraction shows the passages supplied alongside its existing question-specific cache. The provenance list covers the request context. Field-level semantic verification remains open.

## Controlled PDF ablation

A four-page fixture tests two-column order, repeated headers and footers, a ruled table, a vector figure caption and one scanned sentence. Column accuracy counts correctly ordered pairs among four annotated blocks. OCR distance is normalized Levenshtein distance. Table QA covers seven deterministic queries with manually specified values and provenance. Peak memory is cumulative within the run. Cold model loading affected the first indexing and search request, so those timings cannot establish warm speedups.

|Measure|Light|Auto with OCR off|Auto with OCR on|
|---|---:|---:|---:|
|Parsing ms/page|13.88|15.57|42.82|
|Pages/sec|72.05|64.25|23.35|
|Reading order|5/6|6/6|6/6|
|Recurring margins removed|No|Yes|Yes|
|OCR CER / WER|1 / 1|1 / 1|0 / 0|
|Table cells extracted correctly|0/9|9/9|9/9|
|Table-row Recall@5|0/3|3/3|3/3|
|Numerical answers and citations correct|0/7|7/7|7/7|
|Figure caption retrieved in top five|No|Yes|Yes|
|Process peak MiB|747|747|820|

The single scan and ruled table are synthetic fixtures. Accuracy on low-resolution OCR, rotated documents, merged cells, borderless tables and multi-page tables remains unmeasured. The FinQA development probe supplied nine uniquely located gold operand pairs from public annotated financial tables. It returned nine correct values and nine correct operand citations. The mapping translates the gold arithmetic program into a scoped query. The result measures structured calculations. PDF extraction and natural-language translation were outside that probe. [PDF ablation](../evaluation/reports/phase3/layout.json) · [FinQA probe](../evaluation/reports/phase3/finqa-tables.json)

## Experimental retrieval and resource limits

The article-title graph found 115 directed mentions over 239 HotpotQA articles. It kept the first three deployed results and gave up to two slots to their neighbors. On 24 validation questions, raw Recall@5 rose from .8542 to .9167, Recall@10 from .9375 to .9792, MRR@10 from .9219 to .9271 and nDCG@10 from .8567 to .8820. Both supporting documents appeared in the top five for 18 versus 20 questions. Paired warm p95 was 226.19 versus 226.20 ms, and the graph built in 68.3 ms. The size and scope of this sample limit generalization. The graph lives in the evaluation code. [Graph ablation](../evaluation/reports/phase3/entity-graph.json)

Docling was absent from the environment and no pre-provisioned artifacts were available. The opt-in adapter falls back to the measured PyMuPDF path on expected setup failures. The ColBERT and ColPali packages, model weights and ready indexes were absent. Visual inference weights were unavailable. Under the staged CPU budget, these experiments and DocVQA/ViDoRe were deferred. No provider requests or paid compute were used.

## Reproduction and verification

Load the [Phase 2 offline environment](PHASE_2_HANDOFF.md) and Phase 3 dependencies. The English data checksum is `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`. The FinQA SHA-256 is stored in the report. Use the [Phase 3D HotpotQA command](PHASE_3D_HANDOFF.md) for the graph data. Existing generated indexes and historical reports can be kept privately for comparison.

```powershell
New-Item -ItemType Directory -Force .phase1/phase3/tessdata
curl.exe -fLsS 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata' -o .phase1/phase3/tessdata/eng.traineddata
curl.exe -fLsS 'https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json' -o .phase1/phase3/finqa-dev.json
$env:TESSDATA_PREFIX = "$PWD/.phase1/phase3/tessdata"
$env:RAG_CACHE = "off"
$env:RAG_RANKER = "L2-int8"
& $p -m evaluation.phase3.layout_bench
& $p -m evaluation.phase3.finqa_tables
& $p -m evaluation.phase3.entity_graph
& $p -m pytest -q tests
& $p -m evaluation.runners.smoke
```

Nine targeted parser, table, incremental, UI and integration tests passed at the layout milestone `a094d1c382834d4ef5a2d545de36d12e785bb51b`. Final regression passed 153 tests with zero failures or skips and one legacy Chroma deprecation warning. Ruff E9/F63/F7/F82 passed. The three implementation milestones were verified against origin/main immediately after push. The pre-existing local table probe and historical table report remain in the workspace. Frozen final sets were untouched.
