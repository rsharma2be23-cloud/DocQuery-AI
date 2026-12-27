from typing import List, Tuple

from langchain_core.documents import Document

from .config import (
    DENSE_TOP_K,
    BM25_TOP_K,
    RRF_K,
    FINAL_TOP_K,
    RERANKER_CANDIDATE_COUNT,
    debug_log,
)
from .vector_store import search_vector_db
from .bm25 import search_bm25, failure
from .rrf import rrf_merge
from .reranker import rerank_candidates


def _run_pipeline(query: str, k: int) -> Tuple[List[Document], dict]:
    """Run the full hybrid retrieval pipeline once, returning both the
    final documents and a diagnostics dict describing every stage.

    Diagnostics are cheap to compute (they're just the intermediate lists
    already produced by the pipeline) and are only rendered to the user
    when DEBUG_MODE is enabled — see frontend/app.py.
    """
    diagnostics: dict = {"query": query}

    # 1. Dense retrieval (already ranked by Chroma; RRF only needs rank
    #    order, so a constant placeholder score is fine here). Guarded so a
    #    transient Chroma/embedding failure degrades to BM25-only instead
    #    of crashing the whole query.
    try:
        dense_docs = search_vector_db(query, k=DENSE_TOP_K)
        dense_meta_scores = [(doc.metadata, doc.metadata.get("dense_distance"), doc.page_content) for doc in dense_docs]
    except Exception as e:
        debug_log("DENSE", f"Failed with {e}. Falling back to BM25-only retrieval.")
        dense_meta_scores = []
        diagnostics["dense_error"] = str(e)
    diagnostics["dense_results"] = [
        {"chunk_id": m.get("chunk_id"), "page": m.get("page_number"), "distance": distance} for m, distance, _ in dense_meta_scores
    ]

    # 2. BM25 retrieval. bm25.search_bm25() already guarantees it never
    #    raises (returns [] on any internal failure), but this call site
    #    is guarded too -- the same defense-in-depth pattern used for the
    #    reranker below -- so a violation of that contract still degrades
    #    to dense-only results instead of crashing the whole query.
    try:
        failure.set(None)
        bm25_meta_scores = search_bm25(query, top_k=BM25_TOP_K)
        if failure.get():
            diagnostics["bm25_error"] = failure.get()
    except Exception as e:
        debug_log("BM25", f"Failed with {e}. Falling back to dense-only retrieval.")
        bm25_meta_scores = []
        diagnostics["bm25_error"] = str(e)
    diagnostics["bm25_results"] = [
        {"chunk_id": m.get("chunk_id"), "page": m.get("page_number"), "score": round(s, 4)}
        for m, s, _ in bm25_meta_scores
    ]

    # 3. RRF fusion.
    fused = rrf_merge(dense_meta_scores, bm25_meta_scores, k=RRF_K)
    diagnostics["rrf_results"] = [
        {"chunk_id": m.get("chunk_id"), "page": m.get("page_number"), "score": round(s, 5)}
        for m, s, _ in fused
    ]

    if not fused:
        diagnostics["reranker_used"] = False
        diagnostics["final_results"] = []
        return [], diagnostics

    # 4. Cross-encoder reranking of the top-N fused candidates, with a
    #    graceful fallback to the RRF ordering on any failure.
    candidates = fused[:RERANKER_CANDIDATE_COUNT]
    try:
        final_candidates = rerank_candidates(query, candidates, top_k=k)
        diagnostics["reranker_used"] = True
    except Exception as e:
        debug_log("RERANKER", f"Failed with {e}. Falling back to RRF results.")
        diagnostics["reranker_used"] = False
        diagnostics["reranker_error"] = str(e)
        final_candidates = fused[:k]

    documents: List[Document] = [
        Document(page_content=text, metadata=meta) for meta, _, text in final_candidates
    ]
    diagnostics["final_results"] = [
        {"chunk_id": doc.metadata.get("chunk_id"), "page": doc.metadata.get("page_number")}
        for doc in documents
    ]
    return documents, diagnostics


def hybrid_search(query: str, k: int = FINAL_TOP_K) -> List[Document]:
    """Perform hybrid retrieval and return a list of LangChain Document objects.

    Query -> dense Chroma retrieval + BM25 retrieval -> RRF fusion ->
    cross-encoder reranking (graceful fallback to RRF on failure) -> top-k
    Document objects with full metadata, ready for
    `generator.answer_document_question` / citation building.
    """
    documents, _ = _run_pipeline(query, k)
    return documents


def hybrid_search_with_diagnostics(query: str, k: int = FINAL_TOP_K) -> Tuple[List[Document], dict]:
    """Same as `hybrid_search`, but also returns a diagnostics dict
    describing every stage of the pipeline (dense results, BM25 results,
    RRF fusion, reranker outcome, final results). Intended for the
    DEBUG_MODE developer diagnostics panel — never shown to normal users.
    """
    return _run_pipeline(query, k)


def comparison_search(query, document_ids):
    docs, info = hybrid_search_with_diagnostics(query)
    selected = []
    missing = []
    for doc_id in dict.fromkeys(document_ids):
        match = next((d for d in docs if d.metadata.get("document_id")==doc_id), None)
        if match is None:
            try:
                match = next(iter(search_vector_db(query,k=1,document_id=doc_id)),None)
            except Exception:
                info["dense_error"] = "Document lookup failed"
        if match is None:
            missing.append(doc_id)
        else:
            selected.append(match)
    info["missing_documents"] = missing
    selected.extend(d for d in docs if d not in selected and len(selected)<FINAL_TOP_K)
    info["comparison_chunks"] = [d.metadata.get("chunk_id") for d in selected]
    return selected,info


def retrieval_warning(info):
    if info.get("missing_documents"):
        return "Comparison incomplete. Evidence is unavailable for one or more documents."
    if any(key in info for key in ("dense_error","bm25_error","reranker_error")):
        return "Retrieval service degraded. Results may be incomplete."
    return ""
