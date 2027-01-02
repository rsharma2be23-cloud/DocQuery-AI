from copy import deepcopy
import os
from typing import List, Tuple

from langchain_core.documents import Document

from . import cache, cancellation, semantic_cache
from .config import FINAL_TOP_K, debug_log
from .vector_store import search_vector_db
from .bm25 import search_bm25, failure
from .rrf import diversify, fuse
from .scope import active_generation
from .search_options import SearchOptions
from .windows import expand
from .branches import dispatch
from .reranker import rerank_candidates
from .telemetry import observe, stage


def _run_pipeline(
    query: str, k: int, *, rerank=True, options=None
) -> Tuple[List[Document], dict]:
    """Run the full hybrid retrieval pipeline once, returning both the
    final documents and a diagnostics dict describing every stage.

    Diagnostics are cheap to compute (they're just the intermediate lists
    already produced by the pipeline) and are only rendered to the user
    when DEBUG_MODE is enabled — see frontend/app.py.
    """
    options = options or SearchOptions.from_env()
    cancellation.checkpoint()
    diagnostics: dict = {"query": query, "fusion": options.fusion}

    def sparse():
        if not options.sparse_k:
            return []
        failure.set(None)
        hits = search_bm25(query, top_k=options.sparse_k)
        if failure.get():
            raise RuntimeError(failure.get())
        return hits

    dense_docs, bm25_meta_scores, info = dispatch(
        lambda: search_vector_db(query, k=options.dense_k) if options.dense_k else [],
        sparse,
        cancel=cancellation.request.get(),
    )
    cancellation.checkpoint()
    diagnostics.update(info)
    for branch in ("dense", "bm25"):
        observe(
            branch,
            info.get(branch + "_ms", 0) / 1000,
            len(dense_docs) if branch == "dense" else len(bm25_meta_scores),
        )
    dense_meta_scores = [
        (d.metadata, d.metadata.get("dense_distance"), d.page_content)
        for d in dense_docs
    ]
    diagnostics["dense_results"] = [
        {
            "chunk_id": m.get("chunk_id"),
            "page": m.get("page_number"),
            "distance": distance,
        }
        for m, distance, _ in dense_meta_scores
    ]

    diagnostics["bm25_results"] = [
        {
            "chunk_id": m.get("chunk_id"),
            "page": m.get("page_number"),
            "score": round(s, 4),
        }
        for m, s, _ in bm25_meta_scores
    ]

    # 3. RRF fusion.
    with stage("fusion"):
        fused = fuse(
            query,
            dense_meta_scores,
            bm25_meta_scores,
            options.fusion,
            options.damping,
            options.weight,
        )
        fused = diversify(fused, 1, len(fused))
    budget = options.candidates
    if options.policy and rerank:
        from .adaptive import decide, branch_order

        try:
            route, budget = decide(
                options.policy, query, dense_meta_scores, bm25_meta_scores
            )
            if route == "correct":
                wider = search_bm25(query, top_k=max(30, options.sparse_k))
                if failure.get():
                    raise RuntimeError(failure.get())
                fused = diversify(
                    fuse(
                        query,
                        dense_meta_scores,
                        wider or bm25_meta_scores,
                        "rrf",
                        options.damping,
                        0.5,
                    ),
                    1,
                    30,
                )
            else:
                fused = branch_order(route, dense_meta_scores, bm25_meta_scores, fused)
            diagnostics.update(route=route, pairs=min(len(fused), budget))
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            IndexError,
        ) as exc:
            diagnostics.update(route="fallback", routing_error=type(exc).__name__)
            budget = options.candidates
    diagnostics["rrf_results"] = [
        {
            "chunk_id": m.get("chunk_id"),
            "page": m.get("page_number"),
            "score": round(s, 5),
        }
        for m, s, _ in fused
    ]

    if not fused:
        diagnostics["reranker_used"] = False
        diagnostics["final_results"] = []
        return [], diagnostics

    # 4. Cross-encoder reranking of the top-N fused candidates, with a
    #    graceful fallback to the RRF ordering on any failure.
    candidates = fused[:budget]
    final_candidates = diversify(fused, options.diversity, k)
    diagnostics["reranker_used"] = False
    if rerank and candidates:
        try:
            with stage("rerank"):
                ranked = rerank_candidates(
                    query,
                    candidates,
                    top_k=len(candidates) if options.diversity < 1 else k,
                )
            observe("rerank_pairs", items=len(candidates))
            final_candidates = diversify(ranked, options.diversity, k)
            final_candidates.extend(
                fused[len(candidates) : len(candidates) + k - len(final_candidates)]
            )
            diagnostics["reranker_used"] = True
        except Exception as e:
            debug_log("RERANKER", f"Failed with {e}. Falling back to RRF results.")
            diagnostics["reranker_error"] = str(e)

    cancellation.checkpoint()
    documents: List[Document] = expand(
        [
            Document(page_content=text, metadata=meta)
            for meta, _, text in final_candidates
        ]
    )
    diagnostics["final_results"] = [
        {
            "chunk_id": doc.metadata.get("chunk_id"),
            "page": doc.metadata.get("page_number"),
        }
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
    documents, _ = hybrid_search_with_diagnostics(query, k)
    return documents


def hybrid_search_with_diagnostics(
    query: str, k: int = FINAL_TOP_K, *, rerank=True, options=None
) -> Tuple[List[Document], dict]:
    """Same as `hybrid_search`, but also returns a diagnostics dict
    describing every stage of the pipeline (dense results, BM25 results,
    RRF fusion, reranker outcome, final results). Intended for the
    DEBUG_MODE developer diagnostics panel — never shown to normal users.
    """
    options = options or SearchOptions.from_env()
    scope = active_generation()
    if (
        scope
        and os.getenv("RAG_RETRIEVAL_PROFILE") == "replay"
        and rerank
        and not options.policy
    ):
        from . import replay_search

        try:
            with stage("dense"):
                return replay_search.retrieve(query, k)
        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            AssertionError,
            MemoryError,
        ):
            cancellation.checkpoint()
            docs, info = _run_pipeline(query, k, rerank=rerank, options=options)
            return docs, dict(info, profile="standard", profile_fallback=True)
    if options.policy or not scope or not cache.enabled():
        return _run_pipeline(query, k, rerank=rerank, options=options)
    identity = (
        scope,
        k,
        rerank,
        options,
        tuple(
            os.getenv(name)
            for name in (
                "RAG_ENCODER",
                "RAG_RANKER",
                "RAG_CONTEXT_BUDGET",
                "RAG_PAIR_LIMIT",
                "RAG_DISPATCH",
                "RAG_DENSE_TIMEOUT",
                "RAG_BM25_TIMEOUT",
            )
        ),
    )
    key = (identity, query)
    cached = cache.retrieval_cache.get(key)
    source = "exact"
    if cached is None and semantic_cache.enabled():
        try:
            cached = semantic_cache.lookup(identity, query)
        except (RuntimeError, ValueError):
            cached = None
        source = "semantic"
    if cached is not None:
        observe("retrieval_cache_hit", items=1)
        docs, info = deepcopy(cached)
        info.update(query=query, cache=source)
        return docs, info
    docs, info = _run_pipeline(query, k, rerank=rerank, options=options)
    observe("retrieval_cache_miss", items=1)
    if docs and not retrieval_warning(info):
        value = deepcopy((docs, info))
        size = len(repr(value).encode("utf8"))
        cache.retrieval_cache.put(key, value, size)
        if semantic_cache.enabled():
            semantic_cache.store(identity, query, value, size)
    return docs, info


def evidence_search(query, allowed, required=(), *, limit=FINAL_TOP_K):
    """Apply the experimental gate only to previews in the active collection."""
    from .sufficiency import assess

    enabled = os.getenv("RAG_EVIDENCE_POLICY") == "calibrated"
    if enabled:
        from dataclasses import replace

        options = replace(
            SearchOptions.from_env(), policy=os.getenv("RAG_EVIDENCE_ROUTER", "rule")
        )
        docs, info = hybrid_search_with_diagnostics(
            query, k=max(5, limit), options=options
        )
    else:
        docs, info = hybrid_search_with_diagnostics(query, k=limit)
    docs = [
        d
        for d in docs
        if d.metadata.get("document_id") in allowed
        and d.metadata.get("document_name") == allowed[d.metadata["document_id"]]
    ]
    if enabled:
        decision = assess(query, docs[:5], info, required)
        if retrieval_warning(info) and decision["action"] == "answer":
            decision["action"] = "qualify"
        info["sufficiency"] = decision
        if decision["action"] == "abstain":
            docs = []
    return docs, info


def comparison_search(query, document_ids, *, limit=FINAL_TOP_K):
    docs, info = hybrid_search_with_diagnostics(query, k=limit)
    selected = []
    missing = []
    for doc_id in dict.fromkeys(document_ids):
        match = next((d for d in docs if d.metadata.get("document_id") == doc_id), None)
        if match is None:
            try:
                match = next(
                    iter(search_vector_db(query, k=1, document_id=doc_id)), None
                )
            except Exception:
                info["dense_error"] = "Document lookup failed"
        if match is None:
            missing.append(doc_id)
        else:
            selected.append(match)
    info["missing_documents"] = missing
    selected.extend(d for d in docs if d not in selected and len(selected) < limit)
    info["comparison_chunks"] = [d.metadata.get("chunk_id") for d in selected]
    return selected, info


def retrieval_warning(info):
    if info.get("missing_documents"):
        return (
            "Comparison incomplete. Evidence is unavailable for one or more documents."
        )
    if any(
        key in info
        for key in ("dense_error", "bm25_error", "reranker_error", "routing_error")
    ):
        return "Retrieval service degraded. Results may be incomplete."
    return ""
