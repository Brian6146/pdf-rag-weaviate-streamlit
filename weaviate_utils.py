from __future__ import annotations

from typing import Optional

import weaviate
from weaviate.classes.init import Auth

from config import (
    WEAVIATE_API_KEY,
    WEAVIATE_ENV,
    WEAVIATE_URL,
    WEAVIATE_INDEX_NAME,
    WEAVIATE_TEXT_KEY,
)


def get_weaviate_client() -> weaviate.WeaviateClient:
    """
    Returns a connected Weaviate client.

    Defaults to a local instance (e.g., Docker on localhost:8080).
    For Weaviate Cloud, set WEAVIATE_ENV=cloud and configure WEAVIATE_URL and WEAVIATE_API_KEY.
    """
    if WEAVIATE_ENV.lower() == "cloud":
        if not WEAVIATE_API_KEY:
            raise RuntimeError(
                "WEAVIATE_API_KEY is required when WEAVIATE_ENV is set to 'cloud'."
            )
        client = weaviate.connect_to_wcs(
            cluster_url=WEAVIATE_URL,
            auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
        )
    else:
        # For local usage we rely on the default localhost:8080 settings.
        client = weaviate.connect_to_local()

    return client


def get_vector_store(
    embedding,
    client: Optional[weaviate.WeaviateClient] = None,
):
    """
    Returns a LangChain WeaviateVectorStore instance.
    """
    from langchain_weaviate import WeaviateVectorStore

    if client is None:
        client = get_weaviate_client()

    vector_store = WeaviateVectorStore(
        client=client,
        index_name=WEAVIATE_INDEX_NAME,
        text_key=WEAVIATE_TEXT_KEY,
        embedding=embedding,
    )
    return vector_store

