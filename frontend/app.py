import os
import sys


import streamlit as st

# Force Python to find the backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.services.ingest import prepare
from backend.services.scope import generation
from backend.services.generator import (
    answer_document_question,
    answer_comparison_question,
)
from backend.services.retrieval import (
    hybrid_search_with_diagnostics,
    comparison_search,
    retrieval_warning,
)
from backend.services.query_intent import detect_intent, Intent, INVENTORY_PHRASES
from backend.services.query_rewrite import rewrite_query
from backend.services.summarizer import summarize_document
from backend.services.structured_extraction import extract_structured_data
from backend.services.config import is_debug
from backend.answers import offline_summary, extracted_fields

DEBUG_MODE_ENABLED = is_debug()

# --- 1. UI CONFIGURATION ---
st.set_page_config(page_title="DocQuery-AI", layout="centered")
st.title("DocQuery-AI")
st.caption("Search your PDFs and check answers against cited pages.")
if os.getenv("RAG_RETRIEVAL_PROFILE") == "replay":
    st.caption("Local Granite GPU search requested. Standard retrieval is available as a fallback.")

# --- 2. SESSION STATE INIT ---
# All keys accessed anywhere below must be initialized here first. In
# particular, `all_chunks` / `all_metadatas` must exist before the upload
# handler appends to them, or Streamlit raises AttributeError on first use.
st.session_state.setdefault("db_ready", False)
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("active_documents", [])
st.session_state.setdefault("all_chunks", [])
st.session_state.setdefault("all_metadatas", [])

if DEBUG_MODE_ENABLED:
    st.caption(
        "🔧 DEBUG_MODE is on — retrieval diagnostics will be shown below each answer. Never share these logs; they are for local development only."
    )


def _distinct_documents() -> dict:
    """Map document_id -> document_name for every distinct document
    currently loaded in this session (derived from chunk metadata)."""
    seen: dict[str, str] = {}
    for m in st.session_state.all_metadatas:
        doc_id = m.get("document_id")
        if doc_id and doc_id not in seen:
            seen[doc_id] = m.get("document_name", doc_id[:8])
    selected = st.session_state.get("selected_documents")
    return (
        seen
        if selected is None
        else {key: name for key, name in seen.items() if key in selected}
    )


def _text_chunks_for_document(document_id: str) -> list[str]:
    """Text-only chunks (figures excluded) for a given document_id, in
    ingestion order — used for summarization."""
    return [
        c
        for c, m in zip(st.session_state.all_chunks, st.session_state.all_metadatas)
        if m.get("document_id") == document_id
        and m.get("type") not in {"image", "figure_caption"}
    ]


def _handle_summary() -> str:
    docs = _distinct_documents()
    if not docs:
        return "No documents are currently loaded to summarize."

    if len(docs) == 1:
        doc_id, doc_name = next(iter(docs.items()))
        return summarize_document(doc_id, doc_name, _text_chunks_for_document(doc_id))

    sections = []
    for doc_id, doc_name in docs.items():
        summary = summarize_document(
            doc_id, doc_name, _text_chunks_for_document(doc_id)
        )
        sections.append(f"### {doc_name}\n\n{summary}")
    return "\n\n---\n\n".join(sections)


def _handle_extraction(relevant_chunks: list, question: str) -> str:
    if not relevant_chunks:
        return "The provided document does not contain enough information to extract structured data for this request."

    doc_ids = {
        getattr(doc, "metadata", {}).get("document_id") for doc in relevant_chunks
    }
    doc_ids.discard(None)
    single_doc_id = next(iter(doc_ids)) if len(doc_ids) == 1 else None

    result = extract_structured_data(
        single_doc_id or "multi_document_query",
        relevant_chunks,
        force_refresh=(single_doc_id is None),
        question=question,
    )

    if "error" in result:
        msg = f"Structured extraction could not be completed: {result['error']}"
        if "details" in result:
            msg += f"\n\n_Debug details: {result['details']}_"
        return msg

    lines = ["### Structured Extraction Results\n"]
    for field, values in result.items():
        label = field.replace("_", " ").title()
        if values:
            lines.append(f"**{label}:**")
            lines.extend(f"- {v}" for v in values)
        else:
            lines.append(f"**{label}:** _not found in the retrieved evidence_")
        lines.append("")
    return "\n".join(lines)


def _handle_query(prompt: str, mode: str) -> tuple[str, dict | None]:
    """Route a user query through: inventory shortcut -> intent
    classification -> query rewriting (follow-ups only) -> hybrid
    retrieval -> generation. Returns (response_text, debug_info_or_None).
    """
    normalized_prompt = " ".join(prompt.lower().split())

    # 1. Inventory shortcut stays instant and independent of mode/LLM.
    if any(phrase in normalized_prompt for phrase in INVENTORY_PHRASES):
        document_lines = "\n".join(
            f"{idx}. {name}"
            for idx, name in enumerate(st.session_state.active_documents, start=1)
        )
        document_count = len(st.session_state.active_documents)
        document_label = "document" if document_count == 1 else "documents"
        return (
            f"You currently have {document_count} {document_label} available:\n\n{document_lines}",
            None,
        )

    # 2. Intent classification. The mode selector, when not "Ask", forces
    #    a specific intent; "Ask" (the default) auto-detects it.
    if mode == "Summarize":
        intent = Intent.SUMMARY
    elif mode == "Compare":
        intent = Intent.COMPARISON
    elif mode == "Extract":
        intent = Intent.EXTRACT
    else:
        intent = detect_intent(prompt)
        if intent == Intent.INVENTORY:
            intent = Intent.NORMAL  # already handled above

    history_for_context = st.session_state.chat_history[
        :-1
    ]  # exclude the just-appended user turn
    if mode == "Evidence" or not st.session_state.get("allow_hosted_text", False):
        from backend.services.evidence import (
            preview,
            render as render_claims,
            relevant_claims,
        )
        from backend.services.retrieval import evidence_search
        from backend.services.table_qa import QUERY, evaluate, render
        from langchain_core.documents import Document

        allowed = _distinct_documents()
        if not allowed:
            return "Select at least one document.", None
        if intent == Intent.COMPARISON and len(allowed) < 2:
            return "Select at least two documents to compare.", None
        if intent == Intent.SUMMARY and normalized_prompt.rstrip(".") in {
            "summary",
            "summarize",
            "summarize the document",
            "overview",
        }:
            return render_claims(
                offline_summary(st.session_state, allowed, len(allowed))
            ), None
        table_docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(st.session_state.all_chunks, st.session_state.all_metadatas)
            if m.get("type") == "table"
            and m.get("document_id") in allowed
            and m.get("document_name") == allowed[m["document_id"]]
        ]
        if table_docs and QUERY.fullmatch(prompt.strip()):
            result = evaluate(prompt, table_docs)
            if result:
                return render(result), None
            if not prompt.lower().startswith(("sum ", "mean ")):
                return (
                    "No unique table with matching rows, column and units was found.",
                    None,
                )

        if intent == Intent.FOLLOW_UP and history_for_context:
            previous = next(
                (
                    m["content"]
                    for m in reversed(history_for_context)
                    if m["role"] == "user"
                ),
                "",
            )
            if previous:
                docs, info = evidence_search(previous[:320] + " " + prompt, allowed)
                return retrieval_warning(info) or preview(
                    prompt, docs, allowed, info
                ), info
        if (
            st.session_state.get("selected_documents") is not None
            or intent == Intent.COMPARISON
        ):
            docs, info = comparison_search(prompt, allowed)
            docs = [
                doc
                for doc in docs
                if allowed.get(doc.metadata["document_id"])
                == doc.metadata["document_name"]
            ]
        else:
            docs, info = evidence_search(prompt, allowed)
        if warning := retrieval_warning(info):
            return warning, info
        answer = preview(
            prompt, docs, allowed, info, compare=intent == Intent.COMPARISON
        )
        if intent == Intent.EXTRACT and answer != render_claims([]):
            fields = extracted_fields(relevant_claims(prompt, docs))
            if fields["quantities"]:
                quantities = [
                    " ".join(filter(None, (v["value"], v["unit"])))
                    for v in fields["quantities"]
                ]
                answer += "\n\nQuantities in cited evidence\n" + "\n".join(quantities)
        return answer, info

    # 3. Summarization does not need retrieval — it works from the full
    #    stored document text directly.
    if intent == Intent.SUMMARY:
        if mode == "Summarize" and prompt.strip().lower() not in {
            "summarize",
            "summarize the document",
            "summary",
        }:
            from backend.services.evidence import preview
            from backend.services.retrieval import evidence_search

            allowed = _distinct_documents()
            docs, info = evidence_search(prompt, allowed)
            return preview(prompt, docs, allowed, info), info
        return _handle_summary(), None

    # 4. Query rewriting for follow-ups: retrieval-only, original question
    #    is still what gets sent to the generator.
    retrieval_query = prompt
    if intent == Intent.FOLLOW_UP and history_for_context:
        retrieval_query = rewrite_query(prompt, history_for_context)

    # 5. Hybrid retrieval: dense + BM25 -> RRF -> cross-encoder rerank.
    if intent == Intent.COMPARISON:
        relevant_chunks, debug_info = comparison_search(
            retrieval_query, _distinct_documents()
        )
    else:
        relevant_chunks, debug_info = hybrid_search_with_diagnostics(retrieval_query)
    allowed = _distinct_documents()
    relevant_chunks = [
        doc for doc in relevant_chunks if doc.metadata.get("document_id") in allowed
    ]
    warning = retrieval_warning(debug_info)
    if warning and (not relevant_chunks or debug_info.get("missing_documents")):
        return warning, debug_info
    if debug_info.get("profile_fallback"):
        st.caption("GPU search unavailable. Used standard retrieval.")
    debug_info["intent"] = intent.value
    debug_info["original_query"] = prompt
    debug_info["retrieval_query"] = retrieval_query

    # 6. Generation.
    if intent == Intent.EXTRACT:
        response = _handle_extraction(relevant_chunks, prompt)
        from backend.services.generator import _build_sources

        source_list = _build_sources(relevant_chunks)
        if source_list:
            response += "\n\nPassages supplied for extraction\n\n" + "\n".join(
                f"- {source}" for source in source_list
            )
    elif intent == Intent.COMPARISON:
        response = answer_comparison_question(
            prompt, relevant_chunks, history_for_context
        )
    else:
        response = answer_document_question(
            prompt, relevant_chunks, history_for_context
        )

    return (warning + "\n\n" if warning else "") + response, debug_info


def show_message(message):
    if message.get("verbatim") or message["role"] == "user":
        st.text(message["content"])
    else:
        st.markdown(message["content"])
    if message.get("evidence"):
        with st.expander("Supporting passages"):
            for label, passage in message["evidence"]:
                st.text(label)
                st.text(passage)


def cited_passages(answer):
    # Only expand cited excerpts from the currently selected snapshot.
    allowed = _distinct_documents()
    return [
        (f"{meta['document_name']} \u00b7 page {meta['page_number']}", text)
        for text, meta in zip(
            st.session_state.all_chunks, st.session_state.all_metadatas, strict=True
        )
        if meta.get("document_id") in allowed
        and allowed[meta["document_id"]] == meta.get("document_name")
        and meta.get("evidence_id")
        and f" \u00b7 {meta['evidence_id']}]" in answer
    ]


# --- 3. SIDEBAR & DOCUMENT UPLOAD ---
with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Add trusted PDFs",
        type="pdf",
        accept_multiple_files=True,
        help="Each build replaces the active collection with the selected files.",
    )
    with st.expander("External inference"):
        st.checkbox(
            "Send selected passages and questions to Groq for generation",
            value=False,
            key="allow_hosted_text",
        )
        if os.getenv("RAG_ALLOW_VISION") == "on":
            st.checkbox(
                "Send extracted PDF images to OpenAI during indexing",
                value=False,
                key="allow_hosted_vision",
            )

    if st.button("Build index", type="primary", width="stretch"):
        if not uploaded_files:
            st.error("Please upload at least one PDF.")
        else:
            with st.status("Building the workspace index", expanded=True) as status:
                try:
                    previous = st.session_state if st.session_state.db_ready else None
                    snapshot = prepare(
                        uploaded_files,
                        st.text,
                        previous=previous,
                        allow_vision=st.session_state.get("allow_hosted_vision", False),
                    )
                except Exception as exc:
                    status.update(
                        label="Build failed. Previous collection retained.",
                        state="error",
                    )
                    st.error(
                        str(exc)
                        if isinstance(exc, ValueError)
                        else "Check file, model and storage availability."
                    )
                else:
                    st.session_state.update(snapshot)
                    st.session_state.pop("selected_documents", None)
                    status.update(
                        label="Index ready",
                        state="complete",
                        expanded=False,
                    )

# --- 4. MAIN CHAT EXPERIENCE ---
if st.session_state.db_ready:
    st.subheader("Ask your documents")
    documents = {
        m["document_id"]: m["document_name"]
        for m in st.session_state.all_metadatas
        if m.get("document_id") and m.get("document_name")
    }
    st.caption(
        f"{len(documents)} active "
        + ("document" if len(documents) == 1 else "documents")
    )
    if len(documents) == 1:
        st.text(next(iter(documents.values())))
    if len(documents) > 1:
        st.multiselect(
            "Documents to query",
            documents,
            default=list(documents),
            format_func=documents.get,
            key="selected_documents",
        )
    for name, issues in st.session_state.get("processing_warnings", {}).items():
        st.warning(name + "\n\n" + "\n".join(issues))

    mode = st.radio(
        "Mode",
        ["Ask", "Evidence", "Summarize", "Compare", "Extract"],
        horizontal=True,
        index=0,
        help=(
            "Ask (default) auto-detects follow-ups, comparisons, summaries, "
            "and extraction requests from your question. Use the other "
            "modes to force a specific action for your next message."
        ),
    )

    if mode == "Summarize":
        st.caption(
            'Ask for a "summary" to extract a cited lead from each selected document.'
        )
    elif mode == "Compare":
        st.caption(
            "Select at least two documents and name the fact you want to compare."
        )
    if st.session_state.chat_history:
        st.button(
            "Clear conversation",
            on_click=lambda: st.session_state.update(chat_history=[]),
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            show_message(msg)

    if prompt := st.chat_input("Ask a question about the selected documents"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.text(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching the selected documents"):
                try:
                    with generation(st.session_state.index_directory):
                        response, debug_info = _handle_query(prompt, mode)
                except (OSError, RuntimeError, ValueError):
                    response = "The request could not finish. Check the local models and index, then try again."
                    debug_info = None
                verbatim = (
                    mode == "Evidence"
                    or not st.session_state.get("allow_hosted_text", False)
                    or (mode == "Summarize" and debug_info is not None)
                )
                message = dict(
                    role="assistant",
                    content=response,
                    verbatim=verbatim,
                    evidence=cited_passages(response) if verbatim else [],
                )
                show_message(message)
                if DEBUG_MODE_ENABLED and debug_info:
                    with st.expander("🔍 Debug: Retrieval Diagnostics"):
                        st.json(debug_info)

        st.session_state.chat_history.append(message)
else:
    st.info("Upload one or more trusted PDFs under Documents, then choose Build index.")
