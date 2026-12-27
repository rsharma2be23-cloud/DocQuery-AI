"""Offline smoke test with in-memory PDF uploads and installed CPU models."""

import os
from io import BytesIO
from pathlib import Path

import fitz


def upload(name, text):
    with fitz.open() as pdf:
        pdf.new_page().insert_text((40, 50), text)
        data = BytesIO(pdf.tobytes())
        data.name = name
        return data


def main():
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    for name in ("OPENAI_API_KEY", "GROQ_API_KEY"):
        os.environ.pop(name, None)
    from backend.services import config, ingest, retrieval, generator
    from backend.services.scope import generation

    config.DATA_DIR = str(Path(".phase1/smoke").resolve())
    a = upload("Canal.pdf", "The canal survey counted sixteen otters in April.")
    b = upload("Lake.pdf", "The lake survey counted eleven otters in May.")
    first = ingest.prepare([a, b, a])
    other = ingest.prepare([b], previous=first)
    assert first["active_documents"] == ["Canal.pdf", "Lake.pdf"]
    assert other["indexing_stats"] == {
        "reused_vectors": 1,
        "embedded_texts": 0,
        "chunks": 1,
        "reused_documents": 1,
    }
    with generation(other["index_directory"]):
        docs, info = retrieval.hybrid_search_with_diagnostics("otter survey")
        assert [d.metadata["document_name"] for d in docs] == ["Lake.pdf"]
        assert info["reranker_used"] and not retrieval.retrieval_warning(info)
    with generation(first["index_directory"]):
        ids = [m["document_id"] for m in first["all_metadatas"]]
        docs, info = retrieval.comparison_search("Compare otter counts", ids)
        assert info["reranker_used"] and not retrieval.retrieval_warning(info)
        assert generator._build_sources(docs) == [
            "Canal.pdf, Page 1",
            "Lake.pdf, Page 1",
        ]
        assert all(d.metadata["evidence_id"] for d in docs)
    print(
        "Verified two isolated PDF snapshots, incremental reuse and removal, "
        "deduplication, neural reranking and page citations."
    )


if __name__ == "__main__":
    main()
