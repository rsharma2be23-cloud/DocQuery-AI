# Document RAG Assistant

A local-first Retrieval-Augmented Generation (RAG) application for asking questions about uploaded PDF documents. It combines dense vector search and BM25 keyword search (fused with Reciprocal Rank Fusion and cross-encoder reranking), query intent classification and rewriting, multi-document comparison, figure/chart understanding, hierarchical summarization, and schema-validated structured extraction — all answers are grounded strictly in retrieved evidence, with page and figure citations, and the app degrades gracefully rather than crashing whenever an optional dependency or external API is unavailable.

## Features

- Upload one or more PDF documents; extract text and meaningful figures (PyMuPDF), with SHA-256 document IDs for identity and caching
- **Hybrid retrieval**: dense vector search (FastEmbed + ChromaDB) combined with BM25 keyword search (`rank-bm25`, persisted under `data/bm25_index/`) via Reciprocal Rank Fusion, then reranked by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Query intelligence**: rule-based intent classification (normal / follow-up / comparison / summary / extract / inventory) and LLM-based follow-up query rewriting (retrieval-only — the user's original question always goes to the generator)
- **Multi-document reasoning**: comparison questions group evidence by document and explicitly call out missing or conflicting evidence instead of blending sources
- **Figure/chart understanding**: extracted figures are described by `gpt-4o-mini` (optional — the app runs text-only if unconfigured) and become retrievable alongside text chunks
- **Hierarchical summarization**: chunk-level summaries aggregated into one structured final summary (Overview, Key Findings, Methodology, Results, Limitations, Beginner-Friendly Explanation), cached by document
- **Structured extraction**: schema-validated JSON (experiments, datasets, models, metrics, key findings) via Pydantic, with a corrective retry and a safe controlled error if validation still fails
- Grounded answers only — explicit "not enough information" responses instead of fabrication, with an inventory-query shortcut that never touches retrieval or the LLM
- Prompt-injection defense: retrieved passages are treated as evidence, never as instructions
- Every derived artifact (BM25 index, figure descriptions, summaries, extractions) is cached by the source PDF's SHA-256 hash, so unchanged documents are never reprocessed and changed documents never reuse stale data
- Optional `DEBUG_MODE=1` developer diagnostics panel showing the full retrieval trace (never shown to normal users, never includes secrets)

## Architecture

```text
PDF upload
    │
    ▼
Parser (PyMuPDF): per-page text + extracted figures, SHA-256 document_id
    │
    ├──▶ Metadata-aware chunking (tiktoken) ──▶ per-chunk metadata (document_id, page, chunk_id, ...)
    │
    └──▶ Vision (gpt-4o-mini, optional): figure descriptions, cached by document_id
    │
    ▼
Text chunks + figure-description chunks together
    │
    ├──▶ ChromaDB (dense vectors, FastEmbed)
    └──▶ BM25 index (data/bm25_index/, persisted, rebuilt once per ingestion)

User Query
    │
    ▼
Inventory shortcut? ──yes──▶ instant answer, no retrieval/LLM
    │ no
    ▼
Intent classification (rule-based) ──▶ query rewrite (follow-ups only, LLM, retrieval-only)
    │
    ▼
Hybrid retrieval: Dense (Chroma) + BM25 ──▶ RRF fusion ──▶ Cross-encoder rerank
    (graceful fallback to RRF order if reranking fails)
    │
    ▼
Groq generation, grounded in retrieved evidence
    (normal/follow-up · multi-document comparison · structured extraction)
    │
    ▼
Answer + Sources (document, page, figure id when applicable)
```

## Core Features (at a glance)

| Capability | Implementation |
| :--- | :--- |
| Dense vector search | FastEmbed (`sentence-transformers/all-MiniLM-L6-v2`) + ChromaDB |
| BM25 keyword search | `rank-bm25`, persisted under `data/bm25_index/`, rebuilt once per ingestion (not per query) |
| Reciprocal Rank Fusion | Hand-written rank-based fusion (`score = Σ 1/(k + rank)`), deduplicated by chunk id |
| Cross-encoder reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`; falls back to RRF order on failure |
| Query rewriting | Groq LLM rewrites follow-ups into standalone retrieval queries; falls back to the original query on failure |
| Multi-document reasoning | Evidence grouped by document; explicit "no evidence in this document" instead of fabrication |
| Figure/chart understanding | `gpt-4o-mini` (optional, `OPENAI_API_KEY`); skipped (not faked) if unconfigured |
| Hierarchical summarization | Groq LLM, chunk → partial summaries → final structured summary |
| Structured extraction | Groq LLM + Pydantic schema validation, one corrective retry, safe error on persistent failure |
| Caching | Keyed by SHA-256 document id: BM25 index, figure descriptions, summaries, extractions |
| Prompt-injection defense | System prompts explicitly instruct the LLM to treat passages as evidence, not instructions |
| Source citations | Document name + page number, or document + figure id + page for visual evidence |
| Graceful fallbacks | BM25/dense/reranker/rewrite/vision/summary/extraction failures degrade gracefully — none crash the app |

## Tech Stack

- **Frontend**: Streamlit
- **Backend scaffold**: FastAPI (health check only; the real query path runs through the service layer directly from Streamlit)
- **PDF parsing**: PyMuPDF (`fitz`)
- **Chunking**: `langchain-text-splitters` + `tiktoken`
- **Dense embeddings / vector store**: FastEmbed + ChromaDB (`langchain-chroma`)
- **Keyword search**: `rank-bm25`
- **Reranking**: `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **LLM (text)**: Groq (`llama-3.3-70b-versatile`) via `langchain-groq`
- **Vision (figures)**: `gpt-4o-mini` via the `openai` SDK (optional)
- **Schema validation**: `pydantic`
- **Testing**: `pytest`, `streamlit.testing.v1.AppTest`

## Requirements

- Python 3.11+ (developed/tested against 3.12)
- A Groq API key (required for any answer generation, rewriting, summarization, or extraction)
- An OpenAI API key (optional — enables figure/chart understanding)
- Internet access on first use, to download the FastEmbed embedding model, the cross-encoder reranker, and tiktoken's encoding file (all cached locally afterward)

## Installation

From the project root, create and activate a virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root (never commit this file — it is already excluded via `.gitignore`):

```env
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
DEBUG_MODE=0
```

| Variable | Required | Purpose |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | Powers all answer generation, query rewriting, summarization, and structured extraction. Missing this produces a clear in-chat error message, not a crash. |
| `OPENAI_API_KEY` | No | Enables figure/chart understanding (`gpt-4o-mini`). Without it, ingestion proceeds text-only — no crash, no fabricated figure descriptions. |
| `DEBUG_MODE` | No | Set to `1` to show a retrieval-diagnostics expander (query, intent, dense/BM25/RRF/rerank results) under each answer. Never shown by default; never includes secrets. |

## Running the Application

```powershell
streamlit run frontend/app.py
```

If `streamlit` isn't on your `PATH`:

```powershell
python -m streamlit run frontend/app.py
```

Then open the local URL shown in the terminal (typically `http://localhost:8501`).

### Using the application

1. Upload one or more PDFs from the sidebar and click **Process & Build Memory**. This extracts text and figures, builds the Chroma index, and builds the BM25 index.
2. Ask questions in the chat input. The **Ask** mode (default) auto-detects follow-ups, comparisons, summaries, and extraction requests from your question.
3. Use the **Summarize** / **Compare** / **Extract** mode selector to force a specific action for your next message instead of relying on auto-detection.
4. Ask "what documents do you have?" (or similar) for an instant inventory answer that skips retrieval and the LLM entirely.

## Project Structure

```text
.
├── .env                                # secrets — gitignored, never committed
├── backend/
│   ├── main.py                         # FastAPI health check (not on the real query path)
│   └── services/
│       ├── config.py                   # paths, model names, retrieval tuning, DEBUG_MODE
│       ├── metadata.py                 # SHA-256 document hashing, metadata builders
│       ├── parser.py                   # PDF text + figure extraction (PyMuPDF)
│       ├── chunker.py                  # tiktoken-based chunking
│       ├── vector_store.py             # FastEmbed + ChromaDB
│       ├── bm25.py                     # persisted BM25 index
│       ├── rrf.py                      # Reciprocal Rank Fusion
│       ├── reranker.py                 # cross-encoder reranking
│       ├── retrieval.py                # hybrid_search() — the real retrieval pipeline
│       ├── query_intent.py             # rule-based intent classification
│       ├── query_rewrite.py            # follow-up query rewriting
│       ├── generator.py                # grounded generation, citations, comparison mode
│       ├── vision.py                   # figure/chart understanding (optional)
│       ├── summarizer.py               # hierarchical summarization
│       └── structured_extraction.py    # schema-validated JSON extraction
├── data/
│   ├── chroma_db/                      # dense vector index (gitignored)
│   ├── bm25_index/                     # BM25 index (gitignored)
│   ├── summaries/ vision/ extractions/ # SHA-256-keyed caches (gitignored)
│   ├── images/                         # extracted figures
│   └── sample_document.pdf
├── frontend/
│   └── app.py                          # Streamlit UI + query routing
├── tests/                              # pytest suite (see Testing below)
├── requirements.txt
└── test_extractor.py                   # original end-to-end pipeline smoke test
```

See `context.md` for a full module-by-module reference and `IMPLEMENTATION_STATUS.md` for the current, verified phase-by-phase status.

## Testing

Run the automated test suite from the project root:

```powershell
python -m pytest -q
```

Run the original end-to-end pipeline smoke test:

```powershell
python test_extractor.py
```

The `tests/` suite covers metadata hashing, chunking, PDF parsing, RRF fusion, BM25 build/search/caching, reranking, hybrid retrieval (including every fallback path), citation building, prompt-injection-defense language, query rewriting, vision/summarization/extraction (including graceful handling of a missing `GROQ_API_KEY`), a real end-to-end pipeline wiring test, and a Streamlit `AppTest` cold-start smoke test.

## Limitations

- `backend/main.py` is a scaffolded FastAPI health check only — the real application runs through Streamlit calling the service layer directly, not through this API.
- Figure/chart understanding requires an `OPENAI_API_KEY`; without one, ingestion is text-only by design (not a bug).
- Multi-document `Extract` queries (evidence spanning more than one document) always recompute rather than being cached, since there's no single safe `document_id` cache key for them.
- The embedding model, the cross-encoder reranker, and tiktoken's encoding file are downloaded on first use and require outbound internet access at that time; after that they're cached locally.
- LLM output quality (answer relevance, summary quality, extraction accuracy) depends on Groq's and OpenAI's live models and is not something this repository can guarantee independent of those services.

## Troubleshooting

### `ModuleNotFoundError: No module named 'fitz'` (or any other import error)

Make sure Streamlit and Python are using the same virtual environment:

```powershell
.venv\Scripts\Activate.ps1
python -c "import fitz; print(fitz.__file__)"
python -m streamlit run frontend/app.py
```

### "The assistant is not configured correctly: GROQ_API_KEY is missing"

This is the app's graceful error message, not a crash. Confirm `.env` exists in the project root and contains a valid key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### Embedding, reranker, or tokenizer download errors

FastEmbed, the cross-encoder reranker, and tiktoken download model/encoding assets on first use. Confirm the machine has internet access and can reach Hugging Face and OpenAI's blob storage.

## License

This repository does not currently declare a software license. Add an appropriate license before distributing the project.
