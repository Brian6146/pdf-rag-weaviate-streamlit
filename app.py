from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import streamlit as st

from config import ensure_env
from ingest import ingest_single_pdf
from rag_chain import answer_question


UPLOAD_DIR = Path("data/uploads")


def save_uploaded_file(uploaded_file) -> Optional[Path]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = UPLOAD_DIR / uploaded_file.name

    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    return file_path


def main():
    st.set_page_config(page_title="PDF RAG with Weaviate", page_icon="📚", layout="wide")

    st.title("PDF RAG with LangChain, Weaviate, and Streamlit")
    st.write(
        "Upload one or more PDF files, index them into Weaviate, and ask questions over their content."
    )

    try:
        ensure_env()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    with st.sidebar:
        st.header("PDF Upload")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            if st.button("Ingest uploaded PDFs into Weaviate"):
                with st.spinner("Ingesting PDFs into Weaviate..."):
                    for uf in uploaded_files:
                        tmp_path = save_uploaded_file(uf)
                        ingest_single_pdf(str(tmp_path))
                st.success("Ingestion complete!")

    st.subheader("Ask questions")
    query = st.text_input("Your question about the uploaded PDFs")

    if st.button("Ask"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                try:
                    answer = answer_question(query)
                except Exception as e:
                    st.error(f"Error while querying: {e}")
                else:
                    st.markdown("### Answer")
                    st.write(answer)


if __name__ == "__main__":
    main()

