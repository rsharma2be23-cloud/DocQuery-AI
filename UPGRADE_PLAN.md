# Upgrade Plan for Document RAG Assistant

## Overview
This plan outlines incremental phases to extend the existing **Document RAG Assistant** while preserving its current architecture and codebase. Each phase introduces a specific advanced capability, modifies only the necessary files, adds new components where required, and maintains backward compatibility with the existing Streamlit UI and FastAPI scaffold.

---

## Phase 0 – Foundations & Boilerplate
**Objective**: Establish a solid base for future extensions (async, caching, versioning, observability).

| Item | Details |
|---|---|
| **Existing files to modify** | `backend/main.py`, `frontend/app.py`, `backend/services/vector_store.py` |
| **New files** | `backend/services/cache.py`, `backend/services/versioning.py`, `backend/monitoring.py`, `backend/auth.py` (optional lightweight token auth) |
| **Dependencies** | `aiocache`, `python-multipart` (for FastAPI file uploads), `pydantic[email]`, `uvicorn[standard]`, `docker` (for CI), `pytest`, `pytest-asyncio` |
| **Existing functionality affected** | Adds async wrappers around vector store & LLM calls; introduces a global in‑memory cache for PDF hashes and embeddings; adds a simple health‑check endpoint already present. |
| **Implementation approach** | • Refactor `vector_store` functions to async (`async def ...`).<br>• Use `aiocache` to memoize embeddings based on a SHA‑256 hash of the PDF bytes.<br>• Store a tiny JSON manifest per document in `data/versions/` (new folder) recording hash, timestamp, and version label.
| **Data‑model changes** | New `data/versions/<hash>.json` files; no DB schema changes. |
| **API changes** | Add `POST /documents` FastAPI endpoint for asynchronous upload (used by Streamlit via HTTP optional). |
| **UI changes** | Streamlit retains existing file uploader; behind the scenes it will call the new async upload endpoint when “Process & Build Memory” is triggered. |
| **Testing strategy** | Unit tests for cache hit/miss, version file creation, and async FastAPI endpoint (via `httpx.AsyncClient`). |
| **Risks** | Race conditions on concurrent uploads – mitigated by file‑level locking in `versioning.py`. |
| **Backward compatibility** | Existing Streamlit flow still works; new endpoint is additive.

---

## Phase 1 – Metadata‑Aware Ingestion & Citations
**Objective**: Capture source document name, page numbers, and optional custom metadata for each chunk; expose citations in LLM responses.

| Item | Details |
|---|---|
| **Existing files** | `backend/services/parser.py`, `backend/services/chunker.py`, `backend/services/vector_store.py` |
| **New files** | `backend/services/metadata.py` (helpers to attach `doc_id`, `page`, `section` metadata). |
| **Dependencies** | `pydantic` (metadata models). |
| **Affected functionality** | Chunk creation now returns a tuple `(text, metadata)`; vector store indexes metadata fields.
| **Implementation** | • Extend `extract_text_and_images` to return a list of `(text, {"source": filename, "page": N})` per page.
• Update `chunk_document_text` to propagate metadata through the splitter using LangChain’s `Document` objects.
• Store metadata in ChromaDB via `metadata={...}` argument.
| **Data‑model** | Chroma metadata fields: `source`, `page`, `doc_hash`.
| **API** | No immediate change; new metadata will be returned by `search_vector_db` (already returns `Document` objects). |
| **UI** | Display citations as `Source: <filename> (Page X)` beneath each answer when the LLM includes them.
| **Testing** | Verify that a chunk’s metadata matches the original PDF page; check that retrieved documents include correct metadata.
| **Risks** | Increased index size; mitigated by selective metadata (only source & page). |
| **Compatibility** | Existing retrieval works unchanged; additional fields are ignored by current code.

---

## Phase 2 – Hybrid Retrieval (Dense + BM25) & Reciprocal Rank Fusion (RRF)
**Objective**: Combine dense vector similarity with classic keyword BM25 retrieval for better recall.

| Item | Details |
|---|---|
| **Existing files** | `backend/services/vector_store.py` (dense search). |
| **New files** | `backend/services/bm25.py` (uses `rank_bm25`), `backend/services/rrf.py` (fusion utility). |
| **Dependencies** | `rank-bm25`, `numpy`. |
| **Affected functionality** | `search_vector_db` will become a higher‑level function that calls both dense and BM25, then merges results via RRF.
| **Implementation** | • Index raw chunk texts into an in‑memory BM25 corpus on document ingestion.
• Store BM25 index in `data/bm25_index.pkl` (pickle) for persistence.
• Implement `rrf_fusion(dense, bm25, k=10)` returning a ranked list of `Document` objects.
| **Data‑model** | No DB changes; BM25 index is a separate persisted pickle.
| **API** | Add optional query param `retrieval=hybrid` to FastAPI `/search` (future endpoint). |
| **UI** | No change; answers may improve automatically.
| **Testing** | Compare relevance scores against dense‑only baseline; unit test RRF weighting.
| **Risks** | BM25 index rebuild cost – mitigated by incremental updates during ingestion.
| **Compatibility** | Dense‑only path unchanged; hybrid mode optional.

---

## Phase 3 – Reranking & Conversational Query Rewriting
**Objective**: Improve result relevance by applying a lightweight reranker and rewrite ambiguous user queries using LLM.

| Item | Details |
|---|---|
| **Existing files** | `backend/services/generator.py` (LLM call). |
| **New files** | `backend/services/reranker.py` (uses cross‑encoder model via `sentence‑transformers`), `backend/services/query_rewriter.py`.
| **Dependencies** | `sentence-transformers`, `torch` (CPU), `transformers`.
| **Affected functionality** | After hybrid retrieval, the top‑N chunks are reranked; user query is first rewritten to a clearer form.
| **Implementation** | • `rewrite_query(user_query)` calls the existing Groq LLM with a short system prompt to produce a canonical question.
• `rerank_chunks(query, candidates)` computes similarity scores with the cross‑encoder and reorders.
| **Data‑model** | No persistent changes.
| **API** | Extend `/search` to accept `rewrite=true` flag.
| **UI** | Show original user query and rewritten version (optional toggle). |
| **Testing** | Mock reranker with deterministic outputs; evaluate improvement in hit‑rate on a held‑out set.
| **Risks** | Adding torch may increase environment size; keep model lightweight (`sentence-transformers/msmarco-MiniLM-L6-v2`). |
| **Compatibility** | Reranking is optional; existing flow bypasses it when flag not set.

---

## Phase 4 – Multi‑Document Reasoning & Comparison
**Objective**: Enable the assistant to synthesize answers that reference multiple uploaded PDFs and produce side‑by‑side comparisons.

| Item | Details |
|---|---|
| **Existing files** | `frontend/app.py`, `backend/services/generator.py`.
| **New files** | `backend/services/aggregator.py` (collects chunks from multiple docs), `backend/services/comparator.py` (optional).
| **Dependencies** | None extra (leverages existing LLM).
| **Affected functionality** | The prompt template will be augmented with a *“Documents Involved”* section listing all source IDs.
| **Implementation** | • When `search_vector_db` returns chunks, include their `source` metadata.
• Pass a list of distinct sources to the system prompt so the LLM can reason across them.
| **Data‑model** | No change.
| **API** | Add a query parameter `multi_doc=true` which triggers the enhanced prompt.
| **UI** | Add a checkbox “Compare across documents” in the sidebar.
| **Testing** | Verify that answers contain citations from more than one document when appropriate.
| **Risks** | Prompt length may exceed token limits – mitigate by limiting to top‑3 sources and using concise citations.
| **Compatibility** | Default behavior unchanged; multi‑doc mode optional.

---

## Phase 5 – Multimodal Understanding (Figures & Charts)
**Objective**: Surface information contained in extracted images using OCR and/or vision models.

| Item | Details |
|---|---|
| **Existing files** | `backend/services/parser.py` (image extraction). |
| **New files** | `backend/services/vision.py` (OCR via `pytesseract` and optional image captioning via `openai/clip`). |
| **Dependencies** | `pytesseract`, `Pillow`, `opencv-python`, `torchvision` (optional for captioning). |
| **Affected functionality** | After PDF parsing, each saved image is processed to extract text; OCR results become additional chunks associated with the originating page.
| **Implementation** | • In `process_upload`, after image files are saved, call `extract_image_text(image_path)` to generate a text snippet.
• Append these snippets as extra chunks with metadata `source=filename`, `page`, `type=image`.
| **Data‑model** | New metadata field `type` (`text` vs `image`). |
| **API** | No change; vision processing occurs during ingestion.
| **UI** | Optionally display extracted figure captions under answers.
| **Testing** | Include PDFs with embedded charts; assert that OCR text appears in retrieved passages.
| **Risks** | OCR accuracy varies; can be toggled off via config flag.
| **Compatibility** | Existing text‑only flow unaffected; images are simply ignored if OCR disabled.

---

## Phase 6 – Structured Document Extraction & Summarization
**Objective**: Parse tables, key‑value pairs, and generate concise document summaries for quick reference.

| Item | Details |
|---|---|
| **Existing files** | `backend/services/parser.py`. |
| **New files** | `backend/services/structured_extractor.py` (uses `pdfplumber`), `backend/services/summarizer.py` (calls Groq with summarization prompt). |
| **Dependencies** | `pdfplumber`, `pandas`.
| **Affected functionality** | During ingestion, tables are converted to CSV/markdown and stored as additional chunks; a summary block is created per document and saved in `data/summaries/`.
| **Implementation** | • Detect table objects via `pdfplumber`; serialize to markdown.
• After full text chunking, generate a 2‑sentence summary via a dedicated LLM call.
| **Data‑model** | New `summary` field stored as a separate Chroma document with `type=summary`.
| **API** | Add endpoint `GET /documents/{id}/summary`.
| **UI** | Sidebar “Show document summary” button.
| **Testing** | Verify table extraction correctness and that summary length stays within limits.
| **Risks** | Large tables may bloat index – store only a snippet or reference external CSV.
| **Compatibility** | Existing pipeline still works; new chunks are simply additional evidence.

---

## Phase 7 – Controlled Agent / Router Workflows
**Objective**: Introduce a lightweight routing layer that can delegate to specialized sub‑agents (e.g., summarizer, comparator, code‑extractor).

| Item | Details |
|---|---|
| **Existing files** | `backend/services/generator.py`. |
| **New files** | `backend/services/router.py` (simple rule‑based router), `backend/services/agents/*.py` (e.g., `summarizer_agent.py`). |
| **Dependencies** | None beyond existing.
| **Affected functionality** | `answer_document_question` will call `router.route(query, context)` which selects the appropriate agent based on intent detection (keyword matching or tiny classification model).
| **Implementation** | • Define intents: `summarize`, `compare`, `fact_question`.
• Router forwards to respective agent functions.
| **Data‑model** | No change.
| **API** | No change; router operates internally.
| **UI** | Add a dropdown “Select mode” (default = QA).
| **Testing** | Unit tests for router intent mapping.
| **Risks** | Over‑engineering – keep router simple and configurable.
| **Compatibility** | Default QA path unchanged.

---

## Phase 8 – Evaluation Framework & Observability
**Objective**: Provide tools to measure retrieval accuracy, latency, and token usage.

| Item | Details |
|---|---|
| **Existing files** | None directly. |
| **New files** | `backend/eval/benchmark.py`, `backend/monitoring.py` (Prometheus metrics exporter). |
| **Dependencies** | `datasets`, `scikit-learn`, `prometheus-client`.
| **Affected functionality** | Wrap calls to vector store and LLM with timing decorators; expose `/metrics` endpoint.
| **Implementation** | • Instrument `search_vector_db` and `answer_document_question` with `@measure_time`.
• Store per‑query logs (query, latency, num_chunks, token usage) in `data/logs/`.
| **API** | Add `/metrics` (Prometheus) and `/logs` (JSON view). |
| **UI** | Admin panel tab showing recent query stats.
| **Testing** | Integration test that ensures metrics endpoint returns expected counters.
| **Risks** | Additional I/O overhead – kept optional via env flag.
| **Compatibility** | Normal operation unaffected when monitoring disabled.

---

## Phase 9 – Production‑Ready FastAPI Layer & Streaming
**Objective**: Expose full RAG functionality through a proper REST API with streaming responses.

| Item | Details |
|---|---|
| **Existing files** | `backend/main.py`. |
| **New files** | `backend/routes/rag.py` (router with `/query` streaming endpoint), `backend/routes/upload.py`.
| **Dependencies** | `fastapi[all]`, `sse-starlette` (Server‑Sent Events for streaming). |
| **Affected functionality** | Streamlit can still import services directly, but can also call the FastAPI `/query` endpoint for real‑time token streaming.
| **Implementation** | • Define `async def query_stream(request: QueryRequest)` that yields chunks of LLM output via `ChatGroq.stream()` (if supported) or manual token chunking.
• Update `backend/main.py` to include routers.
| **Data‑model** | Same as before.
| **API** | `POST /query` (JSON body `{query, history, options}`) returns SSE stream.
| **UI** | Streamlit can consume SSE via `requests` and display tokens as they arrive (optional). |
| **Testing** | End‑to‑end test using `httpx.AsyncClient` streaming response.
| **Risks** | Groq SDK may not provide native streaming – fallback to chunked generation.
| **Compatibility** | Existing health endpoint remains untouched.

---

## Phase 10 – Docker, CI/CD & Security Hardening
**Objective**: Containerize the app, add GitHub Actions workflow, and implement basic authentication.

| Item | Details |
|---|---|
| **Existing files** | None.
| **New files** | `Dockerfile`, `.github/workflows/ci.yml`, `docker-compose.yml`, `backend/auth.py` (JWT middleware). |
| **Dependencies** | `pyjwt`, `cryptography`.
| **Affected functionality** | Application runs inside Docker with environment variables for `GROQ_API_KEY` and optional `JWT_SECRET`.
| **Implementation** | • Multi‑stage Dockerfile (builder → runtime).<br>• CI workflow runs lint, unit tests, and builds Docker image.
| **API** | JWT token required for `/upload` and `/query` when `AUTH_ENABLED=true`.
| **UI** | Streamlit adds a simple login form when auth enabled.
| **Testing** | CI runs `pytest` and Docker build validation.
| **Risks** | Secret leakage – ensure `.env` not copied into image; use Docker secrets.
| **Compatibility** | Auth can be toggled off for local development, preserving existing experience.

---

## Consolidated Phase Summary
| Phase | Core Capability | Primary Files Modified | New Files Introduced |
|------|----------------|------------------------|---------------------|
| 0 | Async & Caching Foundations | `backend/main.py`, `frontend/app.py`, `vector_store.py` | `cache.py`, `versioning.py`, `monitoring.py` |
| 1 | Metadata & Citations | `parser.py`, `chunker.py`, `vector_store.py` | `metadata.py` |
| 2 | Hybrid Retrieval + RRF | `vector_store.py` | `bm25.py`, `rrf.py` |
| 3 | Reranking & Query Rewriting | `generator.py` | `reranker.py`, `query_rewriter.py` |
| 4 | Multi‑Document Reasoning | `frontend/app.py`, `generator.py` | `aggregator.py` |
| 5 | Multimodal (Figures) | `parser.py` | `vision.py` |
| 6 | Structured Extraction & Summaries | `parser.py` | `structured_extractor.py`, `summarizer.py` |
| 7 | Agent Router | `generator.py` | `router.py`, `agents/*.py` |
| 8 | Evaluation & Observability | – | `eval/benchmark.py`, `monitoring.py` |
| 9 | FastAPI Streaming API | `backend/main.py` | `routes/rag.py`, `routes/upload.py` |
|10| Docker, CI/CD & Auth | – | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `auth.py` |

Each phase is **additive** and can be turned on/off via environment flags, guaranteeing that the original Streamlit‑only workflow remains fully functional throughout the upgrade process.

---

## Next Steps
1. **Create `UPGRADE_PLAN.md`** with the above content (this file).
2. Review with the team to prioritize phases.
3. Begin implementation with Phase 0 to lay the groundwork for async processing and caching.

---

*All proposed extensions respect the existing codebase and avoid any destructive restructuring.*
