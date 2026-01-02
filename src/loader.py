import os
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

def load_and_split_docs(path="../data"):
    documents = []

    for file in os.listdir(path):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(path, file))
            text = ""
            for page in reader.pages:
                if page.extract_text():
                    text += page.extract_text()

            documents.append(
                Document(page_content=text, metadata={"source": file})
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(documents)
