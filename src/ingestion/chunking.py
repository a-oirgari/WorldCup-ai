from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from src.config import settings


@lru_cache
def get_tokenizer():
    return AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL)


def count_tokens(text):
    return len(get_tokenizer().encode(text, add_special_tokens=False))


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        get_tokenizer(),
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n", ". ", "; ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        header = f"Article {chunk.metadata['article_number']}: {chunk.metadata['article_title']}"
        chunk.page_content = f"{header}\n{chunk.page_content}"
    return chunks