import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def get_llm():
    """
    Initializes the Groq LLM and keeps the responses factual.
    """

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set in the .env file")

    return ChatGroq(
        temperature=0.1,
        model_name="llama-3.3-70b-versatile",
        api_key=api_key
    )


def answer_document_question(query: str, retrieved_context: list) -> str:
    """
    Answers the user's question using only the content retrieved from the uploaded document.
    """
    llm = get_llm()
    context_text = "\n\n---\n\n".join([doc.page_content for doc in retrieved_context])

    system_prompt = """
    You are an AI assistant that answers questions strictly using the uploaded document content.
    Base your answer only on the provided context.
    If the answer is not contained in the provided context, clearly state that the information is not available in the document.
    Do not hallucinate or use outside knowledge.

    CONTEXT:
    {context}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{query}")
    ])

    chain = prompt | llm
    return chain.invoke({"context": context_text, "query": query}).content