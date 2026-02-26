from __future__ import annotations

from typing import Any, Dict

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from config import ensure_env, OLLAMA_LLM_MODEL, OLLAMA_EMBED_MODEL
from weaviate_utils import get_vector_store


def build_rag_chain():
    """
    Builds and returns a simple RAG chain using Weaviate as the retriever.
    """
    ensure_env()

    embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL)
    vector_store = get_vector_store(embedding=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    system_prompt = (
        "You are a helpful assistant. Use the provided context to answer the user's question. "
        "If the answer is not in the context, say you do not know and do not fabricate."
        "\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{question}"),
        ]
    )

    llm = ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return chain


def answer_question(question: str) -> str:
    chain = build_rag_chain()
    response = chain.invoke(question)
    return response.content

