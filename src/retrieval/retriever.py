from src.config import settings
from src.retrieval.vector_store import get_vector_store


def get_retriever():
    return get_vector_store().as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": settings.TOP_K, "score_threshold": settings.SCORE_THRESHOLD},
    )


def search_with_scores(question, k=settings.TOP_K):
    return get_vector_store().similarity_search_with_relevance_scores(question, k=k)