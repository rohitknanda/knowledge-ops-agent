"""
Document Loader
---------------
Reads enterprise documents and stores them in
the ChromaDB vector store for semantic search.
Uses local HuggingFace Embeddings (no internet needed).
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader,
    TextLoader, DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


def load_documents(docs_dir: str = "./docs"):
    all_docs = []
    for glob, cls in [
        ("**/*.pdf", PyPDFLoader),
        ("**/*.docx", Docx2txtLoader),
        ("**/*.txt", TextLoader),
    ]:
        try:
            loader = DirectoryLoader(docs_dir, glob=glob, loader_cls=cls)
            all_docs.extend(loader.load())
        except Exception as e:
            print(f"[Ingest] WARNING: Failed to load '{glob}' files: {e}")
    print(f"[Ingest] {len(all_docs)} documents loaded from '{docs_dir}'")
    return all_docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    print(f"[Ingest] {len(chunks)} chunks created")
    return chunks


def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    print("[Ingest] Vector store created successfully!")
    return vectorstore


def run_ingestion(docs_dir: str = "./docs"):
    docs = load_documents(docs_dir)
    if not docs:
        print("[Ingest] WARNING: No documents found in docs/ folder!")
        return None
    chunks = split_documents(docs)
    return create_vectorstore(chunks)


if __name__ == "__main__":
    run_ingestion()
