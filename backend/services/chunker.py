from .config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_document_text(raw_text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP)-> list[str]:
    """
    chunk_size = maximum number of tokens per chunk
    chunk_overlap = how many tokens between chunks to preserve content"""
    
    try:
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            model_name="text-embedding-3-small",
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
        )
        
        chunks = text_splitter.split_text(raw_text)
        return chunks
    
    except Exception as e:
        print(f"Error during chunking: {str(e)}")
        return []
