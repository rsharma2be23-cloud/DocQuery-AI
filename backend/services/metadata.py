"""Metadata utilities for Document RAG Assistant.

This module provides helper functions to generate deterministic identifiers and
metadata dictionaries for documents, pages, and chunks. The functions are pure
Python and have no external dependencies beyond the standard library.
"""

import hashlib
import os
from datetime import datetime, timezone
from typing import Dict, Any

def compute_document_hash(pdf_path: str) -> str:
    """Return a SHA-256 hash of the PDF file content.

    The hash is used as a stable ``document_id`` and ``document_version``. The
    function reads the file in binary mode and processes it in 64 KB chunks to
    avoid loading large PDFs entirely into memory.
    """
    sha256 = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()

def build_document_metadata(pdf_path: str, document_name: str) -> Dict[str, Any]:
    """Construct a base metadata dictionary for a document.

    * ``document_id`` – deterministic hash of the PDF file.
    * ``document_name`` – safe filename (no absolute paths).
    * ``document_version`` – same as ``document_id`` for now (can be extended).
    * ``ingest_timestamp`` – ISO‑8601 UTC timestamp of ingestion.
    """
    doc_hash = compute_document_hash(pdf_path)
    timestamp = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0).isoformat() + "Z"
    return {
        "document_id": doc_hash,
        "document_name": os.path.basename(document_name),
        "document_version": doc_hash,
        "ingest_timestamp": timestamp,
    }

def build_chunk_metadata(base_meta: Dict[str, Any], page_number: int, chunk_idx: int) -> Dict[str, Any]:
    """Create metadata for a single chunk.

    ``chunk_idx`` is a zero‑based index *within the document* (not per page).
    ``page_number`` starts at ``1``.
    """
    chunk_id = f"{base_meta['document_id']}_p{page_number}_c{chunk_idx}"
    meta = base_meta.copy()
    meta.update({
        "page_number": page_number,
        "chunk_index": chunk_idx,
        "chunk_id": chunk_id,
        "page_id": f"{base_meta['document_id']}_p{page_number}",
    })
    return meta
