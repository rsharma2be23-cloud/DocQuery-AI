from .config import debug_log


def rewrite_query(original_query: str, conversation_history: list | None) -> str:
    """Rewrite a follow‑up query into a standalone query using the existing
    Groq LLM infrastructure.

    Args:
        original_query: The user's raw follow‑up question.
        conversation_history: List of previous messages (dicts with 'role'
            and 'content'), most recent last.
    Returns:
        A rewritten, self‑contained query string suitable for *retrieval
        only*. If rewriting fails for any reason, returns the original
        query unchanged so retrieval never breaks.

    IMPORTANT: the caller must still pass the ORIGINAL user question (not
    this rewritten one) to the generator — rewriting is a retrieval aid,
    not a replacement for the user's actual question.
    """
    if not conversation_history:
        return original_query

    try:
        # Import lazily to avoid a hard dependency at module import time and
        # to reuse the existing, already-configured Groq client.
        from .generator import get_llm
        from langchain_core.prompts import ChatPromptTemplate

        history_lines = []
        for msg in conversation_history[-5:]:
            role = msg.get("role", "user").upper()
            content = msg.get("content", "").strip()
            if content:
                history_lines.append(f"{role}: {content}")
        history_text = "\n".join(history_lines) if history_lines else "No previous conversation."

        rewrite_prompt = (
            "You rewrite follow-up questions into a single, self-contained "
            "question that can be understood without the conversation "
            "history. Resolve pronouns and references (e.g. 'it', 'the "
            "second one', 'its limitations') using the history below. "
            "Do not answer the question. Output only the rewritten "
            "question, with no preamble or explanation.\n\n"
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"FOLLOW-UP QUESTION: {original_query}\n\n"
            "STANDALONE QUESTION:"
        )

        llm = get_llm()
        chain = ChatPromptTemplate.from_messages([("human", "{prompt}")]) | llm
        response = chain.invoke({"prompt": rewrite_prompt}).content.strip()

        if response:
            debug_log("QUERY_REWRITE", f"'{original_query}' -> '{response}'")
            return response
        return original_query
    except Exception as e:
        debug_log("QUERY_REWRITE", f"Failed with {e}. Using original query.")
        return original_query
