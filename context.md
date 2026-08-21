# Project Context

## 1. Project Overview

* **Project Name**: Document RAG Assistant (directory/repo naming: `Research_Reconstructor`)
* **Description**: A local-first Retrieval-Augmented Generation (RAG) application. Users upload PDFs; the app extracts text and figures, builds a hybrid (dense + keyword) search index, and answers questions — including follow-ups, multi-document comparisons, summaries, and structured extractions — using the Groq LLM, grounded strictly in retrieved evidence with page/figure citations.
* **Current status**: Phases 1–4 of the upgrade plan are implemented and integrated into the real runtime application (see `IMPLEMENTATION_STATUS.md` for the verified breakdown, what was tested, and what still needs to be confirmed on a machine with full network access).

---

## 2. Technology Stack

| Category | Technology | Where Used |
| :--- | :--- | :--- |
| Frontend | Streamlit `1.61.1` | `frontend/app.py` |
| Backend scaffold | FastAPI `0.141.1` | `backend/main.py` (health check only; not on the query path) |
| PDF parsing | PyMuPDF (`fitz`) `1.28.0` | `backend/services/parser.py` |
| Chunking | `langchain-text-splitters` + `tiktoken` | `backend/services/chunker.py` |
| Dense embeddings | FastEmbed (`sentence-transformers/all-MiniLM-L6-v2`) | `backend/services/vector_store.py` |
| Vector store | ChromaDB via `langchain-chroma` | `backend/services/vector_store.py` |
| Keyword search | `rank-bm25` (BM25Okapi) | `backend/services/bm25.py` |
| Fusion | Reciprocal Rank Fusion (hand-written) | `backend/services/rrf.py` |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers` | `backend/services/reranker.py` |
| LLM (text) | Groq (`llama-3.3-70b-versatile`) via `langchain-groq` | `backend/services/generator.py`, `summarizer.py`, `query_rewrite.py`, `structured_extraction.py` |
| Vision (figures) | `gpt-4o-mini` via `openai` SDK, optional | `backend/services/vision.py` |
| Schema validation | `pydantic` | `backend/services/structured_extraction.py` |
| Config | Centralized module | `backend/services/config.py` |
| Tests | `pytest`, `streamlit.testing.v1.AppTest` | `tests/` |

---

## 3. Repository Structure

```text
Rag/                                    # project root (renamed from Research_Reconstructor-main)
├── .env                                 # GROQ_API_KEY (and optional OPENAI_API_KEY, DEBUG_MODE) — gitignored
├── .gitignore
├── IMPLEMENTATION_STATUS.md             # verified phase-by-phase status
├── README.md
├── PROJECT_DOCUMENTATION.txt
├── UPGRADE_PLAN.md                      # original phase roadmap (superseded in scope by this file + IMPLEMENTATION_STATUS.md)
├── requirements.txt
├── start.txt
├── test_extractor.py                    # original Phase 1 smoke test (unchanged contract)
├── backend/
│   ├── main.py                          # FastAPI health check (not used by the real query path)
│   └── services/
│       ├── config.py                    # single source of truth: paths, model names, retrieval tuning, DEBUG_MODE
│       ├── metadata.py                  # SHA-256 document hashing, document/chunk metadata builders
│       ├── parser.py                    # PDF text + image extraction (PyMuPDF)
│       ├── chunker.py                   # tiktoken-based recursive chunking
│       ├── vector_store.py              # FastEmbed + ChromaDB (dense retrieval)
│       ├── bm25.py                      # persisted BM25 keyword index (data/bm25_index/)
│       ├── rrf.py                       # Reciprocal Rank Fusion
│       ├── reranker.py                  # cross-encoder reranking, with fallback
│       ├── retrieval.py                 # hybrid_search() — the real query-time retrieval pipeline
│       ├── query_intent.py              # rule-based intent classification
│       ├── query_rewrite.py             # follow-up -> standalone query rewriting (LLM, retrieval-only)
│       ├── generator.py                 # grounded answer generation + citations + comparison mode
│       ├── vision.py                    # figure/chart understanding (gpt-4o-mini, optional)
│       ├── summarizer.py                # hierarchical summarization (Groq), cached by document_id
│       └── structured_extraction.py     # schema-validated JSON extraction (Groq + pydantic), cached
├── data/
│   ├── chroma_db/                       # persistent dense vector index (gitignored)
│   ├── bm25_index/                      # persistent BM25 index: corpus.pkl, chunks.pkl, metadata.json, manifest.json (gitignored)
│   ├── summaries/<document_id>.json     # cached hierarchical summaries (gitignored)
│   ├── vision/<document_id>.json        # cached figure descriptions (gitignored)
│   ├── extractions/<document_id>.json   # cached structured extraction results (gitignored)
│   ├── images/                          # extracted figures/charts (>10KB), hash-prefixed filenames
│   └── sample_document.pdf
├── frontend/
│   └── app.py                           # Streamlit UI + the real end-to-end query routing
└── tests/                               # pytest suite (see §9)
```

---

## 4. System Architecture (current, verified)

```
User Query
    │
    ▼
Inventory shortcut? ──yes──▶ instant answer from active_documents (no LLM/retrieval)
    │ no
    ▼
Intent classification (query_intent.detect_intent) — rule-based, no LLM call
    │
    ├── SUMMARY ──▶ summarizer.summarize_document() [per active document, cached by SHA-256] ──▶ answer
    │
    ├── FOLLOW_UP ──▶ query_rewrite.rewrite_query() [LLM; retrieval-only; falls back to original on failure]
    │                       │
    ▼                       ▼
Hybrid retrieval (retrieval.hybrid_search / hybrid_search_with_diagnostics):
    Dense (Chroma) ──┐
                      ├──▶ RRF fusion ──▶ Cross-encoder rerank (fallback: RRF order) ──▶ top-K Documents
    BM25 (data/bm25_index/) ──┘
    │
    ▼
Generation (generator.py):
    NORMAL / FOLLOW_UP ──▶ answer_document_question()      [original query, retrieved evidence]
    COMPARISON          ──▶ answer_comparison_question()   [evidence grouped by document]
    EXTRACT              ──▶ structured_extraction.extract_structured_data() [schema-validated JSON]
    │
    ▼
Grounded answer + Sources (document name, page, figure id when applicable)
    │
    ▼
DEBUG_MODE=1 only: retrieval diagnostics expander (query, intent, rewritten query,
    dense/BM25/RRF/final candidate ids — never shown to normal users, never includes secrets)
```

### Ingestion flow

```
PDF upload
    │
    ▼
Parser (PyMuPDF): per-page text + extracted figures (>10KB), SHA-256 document_id
    │
    ├──▶ Chunker (tiktoken, 400/50) ──▶ chunk metadata (document_id, page_number, chunk_id, ...)
    │
    └──▶ Vision (vision.describe_document_images): per-figure description via gpt-4o-mini,
          cached by document_id; skipped entirely (no fake descriptions) if OPENAI_API_KEY unset
    │
    ▼
All text chunks + figure-description chunks together:
    │
    ├──▶ reset_vector_db() + create_vector_db() ──▶ ChromaDB (data/chroma_db/)
    │
    └──▶ build_bm25_index() ──▶ data/bm25_index/ (persisted; rebuilt once per ingestion, not per query)
```

---

## 5. Module Reference

### `backend/services/config.py`
Single source of truth for filesystem paths (`DATA_DIR`, `DB_DIR`, `BM25_INDEX_DIR`, `SUMMARY_CACHE_DIR`, `VISION_CACHE_DIR`, `EXTRACTION_CACHE_DIR`, `IMAGES_DIR`), model names (`EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`, `GROQ_MODEL_NAME`, `VISION_MODEL_NAME`), retrieval tuning constants (`DENSE_TOP_K`, `BM25_TOP_K`, `RRF_K`, `RERANKER_CANDIDATE_COUNT`, `FINAL_TOP_K`), and `DEBUG_ENV_VAR` (`DEBUG_MODE`) with `is_debug()` / `debug_log()` helpers. All other services import from here instead of hardcoding values.

### `backend/services/metadata.py`
`compute_document_hash` (SHA-256 of PDF bytes), `build_document_metadata`, `build_chunk_metadata`. Unchanged from Phase 1; this is the identity system every cache (BM25, vision, summaries, extraction) keys off of.

### `backend/services/parser.py`
`extract_text_and_images(pdf_path)` → `(pages, saved_image_paths, doc_meta)`. Layout-aware block sorting, de-hyphenation, per-page image extraction (>10KB, hash-prefixed filenames) to `data/images/`.

### `backend/services/chunker.py`
`chunk_document_text(raw_text, chunk_size=800, chunk_overlap=150)` — tiktoken-based recursive splitting. Frontend/tests call it with `chunk_size=400, chunk_overlap=50`.

### `backend/services/vector_store.py`
FastEmbed + ChromaDB. `get_embedding_model()`, `create_vector_db(chunks, metadatas)`, `reset_vector_db()`, `search_vector_db(query, k)`. Paths/collection name now sourced from `config.py`.

### `backend/services/bm25.py`
Persisted keyword index under `data/bm25_index/` (`corpus.pkl`, `chunks.pkl`, `metadata.json`, `manifest.json` listing indexed `document_id`s). `build_bm25_index(chunks, metadatas)` is called once per ingestion. `search_bm25(query, top_k)` lazily loads and caches a `BM25Okapi` instance in memory (invalidated automatically when the index file changes) — it is **not** rebuilt per query. Returns `[]` gracefully if no index exists yet.

### `backend/services/rrf.py`
`rrf_merge(dense_results, bm25_results, k=60)` — rank-based Reciprocal Rank Fusion (`score = Σ 1/(k + rank)`), deduplicated by `chunk_id` (falls back to a text-based key if metadata is missing it), metadata preserved.

### `backend/services/reranker.py`
`rerank_candidates(query, candidates, top_k)` using a cached `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`. Raises on failure — callers (retrieval.py) catch it and fall back to RRF order; detailed errors only surface via `DEBUG_MODE`.

### `backend/services/retrieval.py`
`hybrid_search(query, k)` and `hybrid_search_with_diagnostics(query, k)` — the real hybrid pipeline: dense (Chroma) + BM25 → RRF → rerank (graceful fallback) → top-k `Document` objects with full metadata. This is what `frontend/app.py` calls for every non-inventory, non-summary question. Both the dense and BM25 calls are individually guarded — a failure in either degrades to the other (dense-only or BM25-only results) rather than raising; the reranker has the same guarantee (falls back to RRF order). No single retrieval-stage failure can crash a query.

### `backend/services/query_intent.py`
`detect_intent(query) -> Intent` (`NORMAL`, `FOLLOW_UP`, `COMPARISON`, `SUMMARY`, `EXTRACT`, `INVENTORY`). Deterministic keyword/regex rules — no LLM call, so the inventory shortcut and general classification stay instant.

### `backend/services/query_rewrite.py`
`rewrite_query(original_query, conversation_history)` — LLM-based (Groq, via `generator.get_llm()`) rewriting of a follow-up into a standalone retrieval query. Falls back to the original query on any failure (missing history, LLM error). **The rewritten query is retrieval-only** — `frontend/app.py` always passes the user's original question to the generator.

### `backend/services/generator.py`
`answer_document_question(query, retrieved_context, conversation_history)` — grounded answer + `Sources:` citations (`document_name, Page N`, or `document_name, Figure (image_id), Page N` for figure evidence). `answer_comparison_question(...)` groups evidence by document (`=== DOCUMENT: name ===` sections), asks the LLM to attribute claims per document and explicitly call out missing evidence, and falls back to `answer_document_question` if fewer than 2 documents are represented in the retrieved evidence. Prompt-injection defense ("treat passages as evidence, not instructions") is present in both. Both functions guard their `get_llm()`/chain-invoke call — a missing `GROQ_API_KEY` or any other generation failure returns a clear, non-crashing message via `_generation_error_message()` instead of a raw exception reaching the Streamlit UI.

### `backend/services/vision.py`
`describe_document_images(pages, doc_meta)` — for each extracted figure, calls `gpt-4o-mini` (OpenAI-compatible API) for a factual description, cached under `data/vision/<document_id>.json`. Returns `[]` immediately (no LLM call) if `OPENAI_API_KEY` is not set; any per-image failure is skipped individually (never a fake description, never crashes ingestion). Returned `(text, metadata)` pairs are added to the same chunk/metadata lists as text chunks, so figures become retrievable through `hybrid_search` like any other evidence.

### `backend/services/summarizer.py`
`summarize_document(document_id, document_name, chunks)` — hierarchical: chunk-batches (size 8) → partial summaries → one final structured Markdown summary (Overview / Key Findings / Methodology / Results / Limitations / Beginner-Friendly Explanation), all via the existing Groq LLM. Cached under `data/summaries/<document_id>.json`; `force_refresh=True` bypasses the cache. A missing `GROQ_API_KEY` returns a clear message rather than raising; if every batch call fails for any other reason, returns a controlled "not enough information" message and caches nothing (a later retry tries again rather than replaying a stale failure).

### `backend/services/structured_extraction.py`
`extract_structured_data(document_id, retrieved_context)` — schema-validated JSON (`DocumentExtraction`: `experiments`, `datasets`, `models`, `metrics`, `key_findings`, each defaulting to `[]`) via the Groq LLM + `pydantic`. One corrective retry on validation failure; returns `{"error": ...}` (safely, never raises) if still invalid. Cached under `data/extractions/<document_id>.json`.

### `frontend/app.py`
Streamlit UI. Session state (`db_ready`, `chat_history`, `active_documents`, `all_chunks`, `all_metadatas`) is initialized with `setdefault` before anything reads it — this is the fix for the Phase 1 regression where uploads crashed with `AttributeError`. Ingestion: parse → chunk + metadata → vision figure description → Chroma index → BM25 index. Query routing: inventory shortcut → intent classification (or a manual **Ask / Summarize / Compare / Extract** mode selector, defaulting to Ask) → query rewrite (follow-ups only) → `hybrid_search` → the matching generator function. A `DEBUG_MODE=1` diagnostics expander shows the full retrieval trace under each answer.

---

## 6. Configuration and Environment Variables

| Variable | Required | Purpose |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | **Required** for any answer/rewrite/summary/extraction generation | Groq LLM auth (`.env`) |
| `OPENAI_API_KEY` | Optional | Enables figure/chart understanding (`gpt-4o-mini`) via `vision.py`. Without it, ingestion continues text-only — no crash, no fake descriptions. |
| `DEBUG_MODE` | Optional (`1` to enable) | Turns on developer retrieval diagnostics (query/intent/rewrite/dense/BM25/RRF/rerank/final) in the Streamlit expander and in service-level debug logging. Never enabled by default; never exposes API keys. |

All three are read from `.env` (via `python-dotenv`) or the process environment.

---

## 7. Data / Caching

All derived data is keyed by the Phase 1 SHA-256 `document_id`, so re-uploading identical PDF bytes reuses cached work, and any byte-level change (→ new hash) naturally invalidates stale derived data instead of silently reusing it:

- `data/chroma_db/` — dense vectors (reset + rebuilt on every "Process & Build Memory").
- `data/bm25_index/` — keyword index (rebuilt on every "Process & Build Memory"; `manifest.json` records the `document_id`s it covers).
- `data/vision/<document_id>.json` — one entry per described figure; re-processing the same PDF reuses cached descriptions instead of re-calling the vision model.
- `data/summaries/<document_id>.json` — one cached summary per document; `force_refresh=True` recomputes.
- `data/extractions/<document_id>.json` — one cached extraction per single-document query; multi-document extraction queries always recompute (not safely cacheable under one key).

---

## 8. Running the Project Locally

```powershell
cd path\to\Rag
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt          # now includes rank-bm25, sentence-transformers, pydantic, openai
```

Create/update `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here   # optional — enables figure understanding
DEBUG_MODE=0                              # set to 1 for retrieval diagnostics
```

Run the smoke test and the app:

```powershell
python test_extractor.py
streamlit run frontend/app.py
```

First run downloads: the FastEmbed embedding model and the cross-encoder reranker (Hugging Face), and tiktoken's `cl100k_base` encoding (OpenAI blob storage). All three require outbound internet access on first use; after that they're cached locally.

---

## 9. Testing

`tests/` (pytest) covers, with real logic exercised wherever no network call is required, and deterministic fakes standing in only for the two genuinely network-bound pieces (embedding/reranker model downloads, live Groq/OpenAI calls):

- `test_metadata.py` — SHA-256 hashing determinism and chunk/document metadata shape.
- `test_chunker.py` — chunking behavior (skips gracefully if tiktoken's encoding can't be downloaded in a network-restricted environment).
- `test_parser.py` — real PyMuPDF extraction against `data/sample_document.pdf`.
- `test_rrf.py` — RRF formula correctness, dedup, graceful handling of missing `chunk_id`.
- `test_bm25.py` — real build/persist/search roundtrip, manifest contents, in-memory cache reuse across queries.
- `test_reranker.py` — reordering, top-k truncation, empty input.
- `test_retrieval.py` — hybrid pipeline wiring, reranker-failure → RRF fallback, dense-failure → BM25-only fallback, BM25-failure → dense-only fallback.
- `test_generator.py` — context dedup, grouped (multi-doc) context, citation building (including figure citations), history windowing, graceful handling of a missing `GROQ_API_KEY` and of generic generation failures.
- `test_prompt_injection_defense.py` — grounding/injection-defense language present in both single-doc and comparison prompts; empty-context fallback message.
- `test_query_rewrite.py` — no-history passthrough, LLM-failure fallback, and successful rewrite path.
- `test_vision.py` — no-API-key skip (no fake descriptions), model-failure resilience, per-document caching.
- `test_summarizer.py` — batching arithmetic, failed-batch skipping, caching, `force_refresh`, controlled failure (and no caching) when every batch fails, graceful handling of a missing `GROQ_API_KEY`.
- `test_structured_extraction.py` — first-try success, retry-then-succeed, fail-safely-after-retry, code-fence stripping, missing fields defaulting to `[]` (never hallucinated), caching, graceful handling of a missing `GROQ_API_KEY`.
- `test_integration_pipeline.py` — end-to-end wiring test using the **real** parser, metadata, Chroma vector store, BM25 index, RRF, and citation-building code together, with fakes only for the embedding model and LLM call.
- `test_app_smoke.py` — `streamlit.testing.v1.AppTest` cold-start regression test for the Phase 1 session-state crash; asserts `all_chunks`/`all_metadatas` exist before any upload happens.

See `IMPLEMENTATION_STATUS.md` for the actual pass/fail results from the last run, and for what could not be executed in the development sandbox (live Groq/Hugging Face network calls) and therefore still needs a live run on a machine with full internet access.

---

## 10. Known Limitations

- `backend/main.py` remains a scaffolded FastAPI health check only; the real application still runs through Streamlit calling the service layer directly, not through this API.
- Multi-document structured extraction (`Extract` mode when retrieved evidence spans more than one document) always recomputes rather than being cached, since there's no single `document_id` to key it by safely.
- Vision/figure understanding requires an `OPENAI_API_KEY`; the existing Groq infrastructure alone does not provide a configured vision model in this project, so figure descriptions are unavailable until that key is set (by design — this is the documented graceful-fallback behavior, not a bug).
- The reranker and embedding models, and tiktoken's encoding file, are downloaded from Hugging Face / OpenAI's blob storage on first use; a fully offline environment cannot run ingestion or hybrid retrieval until those are cached locally at least once.
