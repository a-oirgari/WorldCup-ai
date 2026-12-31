from src.config import settings
from src.ingestion.chunking import split_documents
from src.ingestion.document_loader import load_pdf
from src.ingestion.preprocessing import preprocess
from src.retrieval.vector_store import get_vector_store


def index_documents(force=False):
    vector_store = get_vector_store()
    count = len(vector_store.get()["ids"])

    if count > 0 and not force:
        print(f"Base déjà indexée ({count} chunks). Rien à faire.")
        return

    if force:
        vector_store.reset_collection()

    pages = preprocess(load_pdf(settings.PDF_PATH))
    chunks = split_documents(pages)
    ids = [f"chunk-{i}" for i in range(len(chunks))]
    vector_store.add_documents(chunks, ids=ids)
    print(f"Indexation terminée : {len(pages)} segments d'articles, {len(chunks)} chunks.")