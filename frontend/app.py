import os
import sys
import tempfile

import streamlit as st

# Force Python to find the backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.services.parser import extract_text_and_images
from backend.services.chunker import chunk_document_text
from backend.services.vector_store import create_vector_db, reset_vector_db
from backend.services.generator import answer_document_question, answer_comparison_question
from backend.services.metadata import build_chunk_metadata
from backend.services.bm25 import build_bm25_index
from backend.services.retrieval import hybrid_search_with_diagnostics
from backend.services.query_intent import detect_intent, Intent, INVENTORY_PHRASES
from backend.services.query_rewrite import rewrite_query
from backend.services.vision import describe_document_images
from backend.services.summarizer import summarize_document
from backend.services.structured_extraction import extract_structured_data
from backend.services.config import is_debug

DEBUG_MODE_ENABLED = is_debug()

# --- 1. UI CONFIGURATION ---
st.set_page_config(page_title="Document RAG Assistant", page_icon="📄", layout="wide")

st.markdown("""
    <style>
    .main {background-color: #0E1117;}
    h1, h2, h3 {color: #00FFB2 !important; font-weight: 600;}
    .stButton>button {
        background-color: #00FFB2;
        color: #0E1117;
        border-radius: 8px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #00CC8E;
        border-color: #00FFB2;
    }
    .css-1d391kg {background-color: #161A22;}
    </style>
""", unsafe_allow_html=True)

st.title("📄 Document RAG Assistant")
st.markdown("*Upload a document, build a local memory, and chat with its contents.*")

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
    st.caption("🔧 DEBUG_MODE is on — retrieval diagnostics will be shown below each answer. Never share these logs; they are for local development only.")


def _distinct_documents() -> dict:
    """Map document_id -> document_name for every distinct document
    currently loaded in this session (derived from chunk metadata)."""
    seen: dict[str, str] = {}
    for m in st.session_state.all_metadatas:
        doc_id = m.get("document_id")
        if doc_id and doc_id not in seen:
            seen[doc_id] = m.get("document_name", doc_id[:8])
    return seen


def _text_chunks_for_document(document_id: str) -> list[str]:
    """Text-only chunks (figures excluded) for a given document_id, in
    ingestion order — used for summarization."""
    return [
        c
        for c, m in zip(st.session_state.all_chunks, st.session_state.all_metadatas)
        if m.get("document_id") == document_id and m.get("type") != "image"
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
        summary = summarize_document(doc_id, doc_name, _text_chunks_for_document(doc_id))
        sections.append(f"### {doc_name}\n\n{summary}")
    return "\n\n---\n\n".join(sections)


def _handle_extraction(relevant_chunks: list, question: str) -> str:
    if not relevant_chunks:
        return "The provided document does not contain enough information to extract structured data for this request."

    doc_ids = {getattr(doc, "metadata", {}).get("document_id") for doc in relevant_chunks}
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
        return f"You currently have {document_count} {document_label} available:\n\n{document_lines}", None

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

    history_for_context = st.session_state.chat_history[:-1]  # exclude the just-appended user turn

    # 3. Summarization does not need retrieval — it works from the full
    #    stored document text directly.
    if intent == Intent.SUMMARY:
        return _handle_summary(), None

    # 4. Query rewriting for follow-ups: retrieval-only, original question
    #    is still what gets sent to the generator.
    retrieval_query = prompt
    if intent == Intent.FOLLOW_UP and history_for_context:
        retrieval_query = rewrite_query(prompt, history_for_context)

    # 5. Hybrid retrieval: dense + BM25 -> RRF -> cross-encoder rerank.
    relevant_chunks, debug_info = hybrid_search_with_diagnostics(retrieval_query)
    debug_info["intent"] = intent.value
    debug_info["original_query"] = prompt
    debug_info["retrieval_query"] = retrieval_query

    # 6. Generation.
    if intent == Intent.EXTRACT:
        response = _handle_extraction(relevant_chunks, prompt)
    elif intent == Intent.COMPARISON:
        response = answer_comparison_question(prompt, relevant_chunks, history_for_context)
    else:
        response = answer_document_question(prompt, relevant_chunks, history_for_context)

    return response, debug_info


# --- 3. SIDEBAR & DOCUMENT UPLOAD ---
with st.sidebar:
    st.header("📂 Document Vault")
    uploaded_files = st.file_uploader("Upload Document PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process & Build Memory", use_container_width=True):
        if not uploaded_files:
            st.error("Please upload at least one PDF.")
        else:
            st.session_state.db_ready = False
            st.session_state.chat_history = []
            st.session_state.active_documents = []
            st.session_state.all_chunks = []
            st.session_state.all_metadatas = []

            with st.status("Building document memory...", expanded=True) as status:
                for idx, file in enumerate(uploaded_files):
                    st.write(f"Parsing Document {idx+1}/{len(uploaded_files)}: {file.name}...")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(file.getvalue())
                        temp_pdf_path = tmp_file.name

                    # Extract pages with metadata and document-level metadata
                    pages, _, doc_meta = extract_text_and_images(temp_pdf_path)
                    st.session_state.active_documents.append(file.name)

                    # Generate chunks and corresponding metadata per page
                    for page in pages:
                        page_num = page["page_num"]
                        page_text = page["text"]
                        page_chunks = chunk_document_text(page_text, chunk_size=400, chunk_overlap=50)
                        for chunk in page_chunks:
                            chunk_idx = len(st.session_state.all_chunks)
                            metadata = build_chunk_metadata(doc_meta, page_number=page_num, chunk_idx=chunk_idx)
                            st.session_state.all_chunks.append(chunk)
                            st.session_state.all_metadatas.append(metadata)

                    # Phase 4: figure/chart understanding. Gracefully skips
                    # (returns []) when vision isn't configured, never
                    # blocks or breaks ingestion.
                    st.write(f"Analyzing figures in {file.name}...")
                    for fig_text, fig_meta in describe_document_images(pages, doc_meta):
                        st.session_state.all_chunks.append(fig_text)
                        st.session_state.all_metadatas.append(fig_meta)

                    try:
                        os.unlink(temp_pdf_path)
                    except OSError:
                        pass

                st.write("Embedding vectors into FastEmbed/ChromaDB...")
                reset_vector_db()
                vector_store = create_vector_db(
                    st.session_state.all_chunks,
                    metadatas=st.session_state.all_metadatas
                )

                st.write("Building BM25 keyword index...")
                build_bm25_index(st.session_state.all_chunks, st.session_state.all_metadatas)

                if vector_store is not None:
                    st.session_state.db_ready = True
                    st.session_state.active_documents = [file.name for file in uploaded_files]
                    status.update(label="Document memory built successfully!", state="complete", expanded=False)
                else:
                    st.error("Unable to build the document memory.")
                    status.update(label="Document memory could not be built.", state="error", expanded=True)

# --- 4. MAIN CHAT EXPERIENCE ---
if st.session_state.db_ready:
    st.subheader("Ask Questions About Your Document")

    mode = st.radio(
        "Mode",
        ["Ask", "Summarize", "Compare", "Extract"],
        horizontal=True,
        index=0,
        help=(
            "Ask (default) auto-detects follow-ups, comparisons, summaries, "
            "and extraction requests from your question. Use the other "
            "modes to force a specific action for your next message."
        ),
    )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask questions about your document..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching document context..."):
                response, debug_info = _handle_query(prompt, mode)
                st.markdown(response)
                if DEBUG_MODE_ENABLED and debug_info:
                    with st.expander("🔍 Debug: Retrieval Diagnostics"):
                        st.json(debug_info)

        st.session_state.chat_history.append({"role": "assistant", "content": response})
else:
    st.info("👈 Please upload one or more PDFs in the sidebar and click 'Process & Build Memory' to activate the assistant.")
