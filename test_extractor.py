from backend.services.parser import extract_text_and_images
from backend.services.chunker import chunk_document_text
from backend.services.vector_store import create_vector_db, search_vector_db
from backend.services.generator import answer_document_question


def run_test():
    pdf_path = "data/sample_document.pdf"

    print("1. Extracting text...")
    raw_text, _ = extract_text_and_images(pdf_path)

    print("2. Chunking text...")
    chunks = chunk_document_text(raw_text, chunk_size=400, chunk_overlap=50)

    print("3. Connecting to vector database...")
    create_vector_db(chunks)

    print("4. Querying the document...")
    relevant_chunks = search_vector_db("What is the document about?", k=3)
    answer = answer_document_question("What is the document about?", relevant_chunks)

    print("\n==============================================")
    print("SUCCESS: Document RAG pipeline executed successfully!")
    print(answer)
    print("==============================================")


if __name__ == "__main__":
    run_test()
