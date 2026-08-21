from backend.services.parser import extract_text_and_images
from backend.services.chunker import chunk_document_text
from backend.services.vector_store import create_vector_db, search_vector_db
from backend.services.generator import answer_document_question
from backend.services.metadata import build_chunk_metadata


def run_test():
    pdf_path = "data/sample_document.pdf"

    print("1. Extracting text...")
    pages, _, doc_meta = extract_text_and_images(pdf_path)

    # Generate chunks and metadata per page
    all_chunks = []
    all_metadatas = []
    for page in pages:
        page_num = page["page_num"]
        page_text = page["text"]
        page_chunks = chunk_document_text(page_text, chunk_size=400, chunk_overlap=50)
        for idx, chunk in enumerate(page_chunks):
            chunk_idx = len(all_chunks)
            metadata = build_chunk_metadata(doc_meta, page_number=page_num, chunk_idx=chunk_idx)
            all_chunks.append(chunk)
            all_metadatas.append(metadata)

    print("3. Connecting to vector database...")
    create_vector_db(all_chunks, metadatas=all_metadatas)

    print("4. Querying the document...")
    relevant_chunks = search_vector_db("What is the document about?", k=3)
    answer = answer_document_question("What is the document about?", relevant_chunks)

    print("\n==============================================")
    print("SUCCESS: Document RAG pipeline executed successfully!")
    print(answer)
    print("==============================================")


if __name__ == "__main__":
    run_test()
