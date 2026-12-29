import re

from langchain_core.documents import Document

from src.config import settings

HEADER = re.compile(r"\A(?:[^\n]*\n\s*[IVX]+\s*\.\s*\n)?\s*\d{1,3}\s*\n")

ARTICLE = re.compile(r"(?m)^ARTICLE\s+(\d+):([^\n]*(?:\n[^a-z\n]+$)*)")


def fix_characters(text):
    text = text.replace("\u00ad", "")
    text = text.replace("\u2011", "-")
    text = text.replace("\xa0", " ")
    return text


def clean_body(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n\s*", "\n", text)
    text = re.sub(r"\n(?!\d+\.\d|\d+\. |[a-z]\) |[ivx]+\. |- )", " ", text)
    return text.strip()


def preprocess(documents):
    segments = []
    number, title = None, None

    for document in documents:
        page = document.metadata["page"]
        if not settings.FIRST_PAGE <= page <= settings.LAST_PAGE:
            continue

        text = HEADER.sub("", fix_characters(document.page_content))


        if not ARTICLE.search(text) and len(text.strip()) < 200:
            continue


        parts = ARTICLE.split(text)
        blocks = [(number, title, parts[0])]
        for i in range(1, len(parts), 3):
            number = int(parts[i])
            title = " ".join(parts[i + 1].split())
            blocks.append((number, title, parts[i + 2]))

        for block_number, block_title, body in blocks:
            body = clean_body(body)
            if block_number is None or len(body) < 50:
                continue
            metadata = {"page": page, "article_number": block_number, "article_title": block_title}
            segments.append(Document(page_content=body, metadata=metadata))

    return segments