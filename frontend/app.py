import os
import sys
import tempfile

import streamlit as st

# Force Python to find the backend
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.services.parser import extract_text_and_images
from backend.services.chunker import chunk_document_text
from backend.services.vector_store import create_vector_db, search_vector_db
from backend.services.generator import answer_document_question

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
if "db_ready" not in st.session_state:
    st.session_state.db_ready = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- 3. SIDEBAR & DOCUMENT UPLOAD ---
with st.sidebar:
    st.header("📂 Document Vault")
    uploaded_files = st.file_uploader("Upload Document PDFs", type="pdf", accept_multiple_files=True)

    if st.button("Process & Build Memory", use_container_width=True):
        if not uploaded_files:
            st.error("Please upload at least one PDF.")
        else:
            with st.status("Building document memory...", expanded=True) as status:
                all_raw_text = ""

                for idx, file in enumerate(uploaded_files):
                    st.write(f"Parsing Document {idx+1}/{len(uploaded_files)}: {file.name}...")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(file.getvalue())
                        temp_pdf_path = tmp_file.name

                    raw_text, _ = extract_text_and_images(temp_pdf_path)
                    all_raw_text += f"\n\n--- DOCUMENT: {file.name} ---\n\n" + raw_text

                st.write("Slicing combined text into semantic chunks...")
                chunks = chunk_document_text(all_raw_text, chunk_size=400, chunk_overlap=50)

                st.write("Embedding vectors into FastEmbed/ChromaDB...")
                create_vector_db(chunks)

                st.session_state.db_ready = True
                status.update(label="Document memory built successfully!", state="complete", expanded=False)

# --- 4. MAIN CHAT EXPERIENCE ---
if st.session_state.db_ready:
    st.subheader("Ask Questions About Your Document")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask questions about your document..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching document context..."):
                relevant_chunks = search_vector_db(prompt, k=5)
                response = answer_document_question(prompt, relevant_chunks)
                st.markdown(response)

        st.session_state.chat_history.append({"role": "assistant", "content": response})
else:
    st.info("👈 Please upload one or more PDFs in the sidebar and click 'Process & Build Memory' to activate the assistant.")
