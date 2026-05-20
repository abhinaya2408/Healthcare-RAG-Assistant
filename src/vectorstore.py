import os

from langchain_community.vectorstores import (
    FAISS
)

from src.config import (
    VECTOR_DB_PATH
)

def load_vectorstore(embeddings):

    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vectorstore

def create_vectorstore(
    split_docs,
    embeddings
):

    vectorstore = FAISS.from_documents(
        split_docs,
        embeddings
    )

    vectorstore.save_local(
        VECTOR_DB_PATH
    )

    return vectorstore