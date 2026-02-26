from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings

from config import ensure_env, OLLAMA_EMBED_MODEL
from weaviate_utils import get_vector_store


def load_pdfs_from_paths(paths: Iterable[Path]):
    docs = []
    for path in paths:
        loader = PyPDFLoader(str(path))
        docs.extend(loader.load())
    return docs


def chunk_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def ingest_pdfs_in_directory(directory: str = "data/pdfs"):
    """
    Ingest all PDFs in the given directory into Weaviate.
    """
    ensure_env()

    pdf_dir = Path(directory)
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")

    pdf_paths: List[Path] = [p for p in pdf_dir.glob("*.pdf") if p.is_file()]
    if not pdf_paths:
        raise RuntimeError(f"No PDF files found in {pdf_dir}")

    documents = load_pdfs_from_paths(pdf_paths)
    chunks = chunk_documents(documents)

    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
    vector_store = get_vector_store(embedding=embeddings)

    vector_store.add_documents(chunks)


def ingest_single_pdf(temp_path: str):
    """
    Ingest a single PDF file (by path) into Weaviate.
    Intended to be used from the Streamlit app for uploaded files.
    """
    ensure_env()

    if not os.path.exists(temp_path):
        raise FileNotFoundError(f"File not found: {temp_path}")

    documents = load_pdfs_from_paths([Path(temp_path)])
    chunks = chunk_documents(documents)

    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
    vector_store = get_vector_store(embedding=embeddings)

    vector_store.add_documents(chunks)


if __name__ == "__main__":
    ingest_pdfs_in_directory()

