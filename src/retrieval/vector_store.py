from langchain_chroma import Chroma

from src.config import settings
from src.embeddings.embedding_model import get_embedding_model


def get_vector_store():
    return Chroma(
        collection_name=settings.COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=str(settings.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )