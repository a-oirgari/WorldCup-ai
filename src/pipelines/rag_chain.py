from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

from src.generation.llm import get_llm
from src.generation.prompts import RAG_PROMPT, REFUSAL_MESSAGE
from src.retrieval.retriever import get_retriever


def format_context(documents):
    return "\n\n".join(doc.page_content for doc in documents)


def format_sources(documents):
    sources = [
        f"Article {d.metadata['article_number']} - {d.metadata['article_title']} "
        f"(page {d.metadata['page']})"
        for d in documents
    ]
    return list(dict.fromkeys(sources))


def finalize(result):
    refused = REFUSAL_MESSAGE.rstrip(".").lower() in result["answer"].lower()
    if refused:
        result["answer"] = REFUSAL_MESSAGE
    result["refused"] = refused
    result["sources"] = [] if refused else format_sources(result["documents"])
    return result


def build_rag_chain():
    generate = (
        RunnablePassthrough.assign(context=lambda x: format_context(x["documents"]))
        | RAG_PROMPT
        | get_llm()
        | StrOutputParser()
    )

    answer = RunnableBranch(
        (lambda x: not x["documents"], lambda x: REFUSAL_MESSAGE),
        generate,
    )

    return (
        {"documents": get_retriever(), "question": RunnablePassthrough()}
        | RunnablePassthrough.assign(answer=answer)
        | RunnableLambda(finalize)
    )