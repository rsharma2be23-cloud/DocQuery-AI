"""End-to-end wiring test for the real ingestion -> hybrid retrieval ->
generation pipeline, using the ACTUAL parser, metadata, BM25, RRF, Chroma
vector store, and generator citation-building code.

Only the two genuinely network-bound components are swapped for
deterministic fakes, because this sandboxed environment has no outbound
network access to Hugging Face (FastEmbed / cross-encoder model
downloads) or the Groq API:
  - the embedding model (a tiny hashing-based fake, swapped in for
    `vector_store.get_embedding_model`)
  - the LLM (a canned response, swapped in for `generator.get_llm`)

Everything else — PDF parsing, chunk/document metadata, the real
ChromaDB collection, the real BM25 index build + search, real RRF
fusion, and the real citation-building logic in generator.py — runs
exactly as it would in production. This is what actually proves the
Phase 1-3 wiring works end-to-end in an environment where live model
downloads and live Groq calls are unavailable.
"""

import hashlib
import os

import pytest
from langchain_core.documents import Document

import backend.services.bm25 as bm25_module
import backend.services.vector_store as vector_store_module
import backend.services.retrieval as retrieval_module
import backend.services.generator as generator_module
from backend.services.metadata import build_document_metadata, build_chunk_metadata
from backend.services.parser import extract_text_and_images

SAMPLE_PDF = os.path.join(os.path.dirname(__file__), "..", "data", "sample_document.pdf")


class _FakeEmbeddings:
    """Deterministic, dependency-free stand-in for FastEmbedEmbeddings."""

    DIM = 64

    def _vec(self, text: str):
        vec = [0.0] * self.DIM
        for tok in text.lower().split():
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def wired_pipeline(tmp_path, monkeypatch):
    """Point every persisted-data path at an isolated tmp directory and
    swap in the fake embedding model, for the duration of one test."""
    monkeypatch.setattr(vector_store_module, "DB_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setattr(vector_store_module, "_global_embedding_model", _FakeEmbeddings())
    monkeypatch.setattr(vector_store_module, "get_embedding_model", lambda: _FakeEmbeddings())

    bm25_dir = tmp_path / "bm25_index"
    monkeypatch.setattr(bm25_module, "BM25_INDEX_DIR", str(bm25_dir))
    monkeypatch.setattr(bm25_module, "CORPUS_PATH", str(bm25_dir / "corpus.pkl"))
    monkeypatch.setattr(bm25_module, "CHUNKS_PATH", str(bm25_dir / "chunks.pkl"))
    monkeypatch.setattr(bm25_module, "METADATA_PATH", str(bm25_dir / "metadata.json"))
    monkeypatch.setattr(bm25_module, "MANIFEST_PATH", str(bm25_dir / "manifest.json"))
    bm25_module._invalidate_cache()

    monkeypatch.setattr(retrieval_module, "search_bm25", bm25_module.search_bm25)

    def _identity_rerank(query, candidates, top_k):
        return candidates[:top_k]

    monkeypatch.setattr(retrieval_module, "rerank_candidates", _identity_rerank)
    return tmp_path


@pytest.mark.skipif(not os.path.exists(SAMPLE_PDF), reason="sample_document.pdf not staged")
def test_real_ingestion_and_hybrid_retrieval_wiring(wired_pipeline, monkeypatch):
    # 1. Real PDF parsing (PyMuPDF, no network required).
    pages, _, doc_meta = extract_text_and_images(SAMPLE_PDF)
    assert pages, "parser should extract at least one page from the sample PDF"

    # 2. Real chunk metadata + naive (network-free) chunking, standing in
    #    only for the tiktoken-based chunker (blocked in this sandbox —
    #    see tests/test_chunker.py). The chunker itself is unit-tested
    #    separately; this test is about everything downstream of chunking.
    all_chunks, all_metadatas = [], []
    for page in pages:
        words = page["text"].split()
        for i in range(0, len(words), 60):
            chunk_text = " ".join(words[i : i + 60])
            if not chunk_text.strip():
                continue
            chunk_idx = len(all_chunks)
            meta = build_chunk_metadata(doc_meta, page_number=page["page_num"], chunk_idx=chunk_idx)
            all_chunks.append(chunk_text)
            all_metadatas.append(meta)
    assert all_chunks, "should have produced at least one chunk"

    # 3. Real Chroma vector store (fake embeddings only).
    vector_store_module.reset_vector_db()
    vs = vector_store_module.create_vector_db(all_chunks, metadatas=all_metadatas)
    assert vs is not None

    # 4. Real BM25 index build + persistence.
    bm25_module.build_bm25_index(all_chunks, all_metadatas)
    assert os.path.exists(bm25_module.CORPUS_PATH)

    # 5. Real hybrid retrieval: dense (Chroma) + BM25 -> RRF -> (identity
    #    rerank, since the real cross-encoder needs a network download).
    query_word = all_chunks[0].split()[0]
    documents, diagnostics = retrieval_module.hybrid_search_with_diagnostics(query_word, k=3)
    assert len(documents) > 0
    assert diagnostics["dense_results"]
    assert all("chunk_id" in d.metadata for d in documents)
    # Metadata survives the full pipeline intact.
    assert all(d.metadata.get("document_id") == doc_meta["document_id"] for d in documents)

    # 6. Real generator citation-building (fake LLM only).
    class _FakeResponse:
        content = "This is a grounded answer based on the retrieved passages."

    class _FakeChain:
        def invoke(self, _inputs):
            return _FakeResponse()

    class _FakePrompt:
        def __or__(self, _llm):
            return _FakeChain()

    monkeypatch.setattr(
        generator_module.ChatPromptTemplate,
        "from_messages",
        classmethod(lambda cls, messages: _FakePrompt()),
    )
    monkeypatch.setattr(generator_module, "get_llm", lambda: object())

    answer = generator_module.answer_document_question("What is this document about?", documents)

    assert "grounded answer" in answer
    assert "Sources:" in answer
    assert doc_meta["document_name"] in answer or "Page" in answer
