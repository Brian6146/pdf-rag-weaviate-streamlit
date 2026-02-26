import os
from dotenv import load_dotenv


load_dotenv()


# --- LLM / embeddings configuration ---
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama" or "openai"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.1:8b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")


# --- Weaviate configuration ---
# Example: local Weaviate via Docker on http://localhost:8080
# If you use Weaviate Cloud, set WEAVIATE_ENV to "cloud" and provide URL/API key.
WEAVIATE_ENV = os.getenv("WEAVIATE_ENV", "local")  # "local" or "cloud"
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY", "")

WEAVIATE_INDEX_NAME = os.getenv("WEAVIATE_INDEX_NAME", "PdfChunks")
WEAVIATE_TEXT_KEY = os.getenv("WEAVIATE_TEXT_KEY", "text")


def ensure_env():
    """
    Basic sanity checks for environment configuration.
    For OpenAI, require an API key; for Ollama, no extra check is needed.
    """
    if LLM_PROVIDER.lower() == "openai" and not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set but LLM_PROVIDER is 'openai'. "
            "Please add it to a .env file or set LLM_PROVIDER=ollama."
        )

