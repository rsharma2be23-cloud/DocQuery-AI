# Document RAG Assistant

A local Retrieval-Augmented Generation (RAG) application for asking questions about uploaded PDF documents. The application extracts document text, splits it into semantic chunks, creates local embeddings, stores those embeddings in ChromaDB, and uses a Groq-hosted language model to generate context-aware answers.

## Features

- Upload one or more PDF documents
- Extract text from uploaded documents with PyMuPDF
- Split document content into overlapping semantic chunks
- Generate local embeddings with FastEmbed
- Store and search vectors with ChromaDB
- Ask questions through an interactive Streamlit chat interface
- Restrict answers to retrieved document context and identify unavailable information
- Preserve conversation history during the active Streamlit session

## Architecture

```text
PDF upload
    ↓
PyMuPDF text extraction
    ↓
Recursive text chunking
    ↓
FastEmbed embeddings
    ↓
ChromaDB vector storage
    ↓
Similarity search
    ↓
Groq LLM with retrieved context
    ↓
Streamlit chat response
```

## Requirements

- Python 3.12 or compatible Python 3 version
- A Groq API key
- Internet access for installing dependencies and downloading embedding/tokenizer assets on first use

## Installation

From the project root, create and activate a virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the pinned dependencies:

```powershell
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The `.env` file is excluded from version control. Never commit or share your API key.

## Running the application

Start Streamlit from the project root:

```powershell
streamlit run frontend/app.py
```

If the `streamlit` command is not available on your `PATH`, run it through the active interpreter:

```powershell
python -m streamlit run frontend/app.py
```

Then open the local URL shown in the terminal, normally:

```text
http://localhost:8501
```

## Using the application

1. Upload one or more PDF documents from the sidebar.
2. Select **Process & Build Memory**.
3. Wait for document extraction, chunking, embedding, and vector storage to finish.
4. Ask questions in the chat input.
5. Review the answer generated from the retrieved document context.

The assistant will state when the requested information is not available in the uploaded document context.

## Project structure

```text
.
├── backend/
│   ├── main.py                    # FastAPI application entry point
│   └── services/
│       ├── chunker.py             # Document text chunking
│       ├── generator.py           # Groq LLM and answer generation
│       ├── parser.py              # PDF text and image extraction
│       └── vector_store.py        # FastEmbed and ChromaDB integration
├── data/
│   ├── chroma_db/                 # Persistent local vector database
│   └── sample_document.pdf        # Sample document for local testing
├── frontend/
│   └── app.py                     # Streamlit application
├── requirements.txt               # Pinned Python dependencies
├── test_extractor.py              # End-to-end pipeline smoke test
└── .env                           # Local secrets; do not commit
```

## Testing

Run the pipeline smoke test from the project root:

```powershell
python test_extractor.py
```

This test extracts the sample PDF, chunks its text, creates or updates the vector database, performs a similarity search, and requests an answer from the configured LLM.

## Troubleshooting

### `ModuleNotFoundError: No module named 'fitz'`

Make sure Streamlit and Python are using the same virtual environment:

```powershell
.venv\Scripts\Activate.ps1
python -c "import fitz; print(fitz.__file__)"
python -m streamlit run frontend/app.py
```

### `GROQ_API_KEY is not set`

Confirm that `.env` exists in the project root and contains a valid key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### Embedding or tokenizer download errors

FastEmbed and the tokenizer may download model assets the first time they are used. Confirm that the machine has internet access and that Python can validate HTTPS certificates.

## License

This repository does not currently declare a software license. Add an appropriate license before distributing the project.
