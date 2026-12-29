"""Centralized configuration for Document RAG Assistant.

Single source of truth for filesystem paths, model names, retrieval
tuning constants, and debug/env-flag handling. All other service
modules should import from here instead of hardcoding or re-declaring
these values.
"""

import os
from contextvars import ContextVar


private_request = ContextVar("private_request", default=False)

# --- Project paths -----------------------------------------------------
# backend/services/config.py -> backend/services -> backend -> <project root>
_SERVICES_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.dirname(_SERVICES_DIR)
PROJECT_ROOT = os.path.dirname(_BACKEND_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DB_DIR = os.path.join(DATA_DIR, "chroma_db")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
BM25_INDEX_DIR = os.path.join(DATA_DIR, "bm25_index")
SUMMARY_CACHE_DIR = os.path.join(DATA_DIR, "summaries")
VISION_CACHE_DIR = os.path.join(DATA_DIR, "vision")
EXTRACTION_CACHE_DIR = os.path.join(DATA_DIR, "extractions")

# --- Vector store / embeddings -----------------------------------------
CHROMA_COLLECTION_NAME = "document_rag"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 4
EMBEDDING_THREADS = 2

# --- Chunking ------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50

# --- Hybrid retrieval tuning ---------------------------------------------
DENSE_TOP_K = 15
BM25_TOP_K = 15
RRF_K = 60
RERANKER_CANDIDATE_COUNT = 20
FINAL_TOP_K = 5

# --- Reranker --------------------------------------------------------------
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --- LLM (existing Groq infrastructure) -----------------------------------
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_TEMPERATURE = 0.1

# --- Vision (Phase 4) --------------------------------------------------------
# Uses the existing configured GenAI infrastructure. gpt-4o-mini requires an
# OPENAI_API_KEY; if it is not configured the vision service gracefully
# degrades to text-only processing (see backend/services/vision.py).
VISION_MODEL_NAME = "gpt-4o-mini"
VISION_ENV_VAR = "OPENAI_API_KEY"
# Minimum image size (bytes) already enforced by the parser (>10KB); vision
# processing additionally skips images below this pixel-area heuristic isn't
# needed since the parser already filters decorative icons.

# --- Debug / observability --------------------------------------------------
DEBUG_ENV_VAR = "DEBUG_MODE"


def is_debug() -> bool:
    """Return True when DEBUG_MODE=1 is set in the environment."""
    return not private_request.get() and os.getenv(DEBUG_ENV_VAR, "").strip() == "1"


def debug_log(tag: str, message: str) -> None:
    """Print a diagnostic line only when DEBUG_MODE is enabled.

    Never include secrets (API keys, tokens) in `message`.
    """
    if is_debug():
        print(f"[{tag}] {message}")
