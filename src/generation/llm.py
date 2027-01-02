from langchain_groq import ChatGroq

from src.config import settings


def get_llm():
    return ChatGroq(
        model=settings.LLM_MODEL,
        api_key=settings.GROQ_API_KEY,
        temperature=0,
        reasoning_effort="low",
        max_retries=10,
    )