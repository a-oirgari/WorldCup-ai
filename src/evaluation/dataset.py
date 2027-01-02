import json

from src.config import settings


def load_test_dataset():
    with open(settings.TEST_DATASET_PATH, encoding="utf-8") as file:
        return json.load(file)


def build_samples(rag_chain, limit=None):
    for item in load_test_dataset()[:limit]:
        result = rag_chain.invoke(item["question"])
        contexts = [doc.page_content for doc in result["documents"]]
        yield {
            "user_input": item["question"],
            "reference": item["reference"],
            "response": result["answer"],
            "retrieved_contexts": contexts or ["No relevant context found."],
            "answerable": item["answerable"],
            "refused": result["refused"],
        }