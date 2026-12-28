from langchain_community.document_loaders import PyPDFLoader


def load_pdf(path):

    file_path = str(path)
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    for document in documents:
        document.metadata = {"page": document.metadata["page"] + 1}
    return documents
