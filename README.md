# PDF RAG with LangChain, Weaviate, and Streamlit

This project is a simple Retrieval-Augmented Generation (RAG) app built with:

- Python
- LangChain (LLM + embeddings + RAG orchestration)
- Weaviate as the vector database
- Streamlit as the UI

You can upload PDF files, index them into Weaviate, and then ask questions over their content.

## 1. Setup

### Create and activate a virtual environment (recommended)

```bash
cd path/to/cursor

python -m venv .venv
.\.venv\Scripts\activate  # On Windows (PowerShell)
# source .venv/bin/activate  # On macOS / Linux
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Configure environment variables

Create a `.env` file in the project root (`cursor` folder).

### Default: local open-source Ollama models (no OpenAI needed)

```bash
LLM_PROVIDER=ollama

# Optional: override these if you want different Ollama models
# OLLAMA_LLM_MODEL=llama3.1:8b
# OLLAMA_EMBED_MODEL=nomic-embed-text

# If using local Weaviate (e.g. Docker on localhost:8080)
WEAVIATE_ENV=local

# If using Weaviate Cloud Service:
# WEAVIATE_ENV=cloud
# WEAVIATE_URL=https://your-cluster.weaviate.network
# WEAVIATE_API_KEY=your_weaviate_api_key
```

To switch back to OpenAI later, set:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key
```

You can also override:

- `WEAVIATE_INDEX_NAME` (default: `PdfChunks`)
- `WEAVIATE_TEXT_KEY` (default: `text`)

These are read in `config.py`.

## 3. Run Weaviate

You need a running Weaviate instance.

- **Local Docker example** (simplified; see official docs for production settings):

```bash
docker run -d --name weaviate \
  -p 8080:8080 \
  -e QUERY_DEFAULTS_LIMIT=25 \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
  semitechnologies/weaviate:latest
```

Or use **Weaviate Cloud Service** and configure `WEAVIATE_ENV`, `WEAVIATE_URL`, and `WEAVIATE_API_KEY` in `.env`.

## 4. Ingest PDFs

You have two options:

- **From the command line**: put PDFs in `data/pdfs` and run:

```bash
python ingest.py
```

- **From the UI** (recommended for quick testing): upload PDFs via the Streamlit app sidebar and click
  “Ingest uploaded PDFs into Weaviate”.

In both cases, documents are chunked and stored in Weaviate with embeddings from your configured provider (Ollama by default).

## 5. Run the Streamlit app

From the project root:

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

### Usage flow

1. Open the app in your browser.
2. Use the sidebar to upload one or more PDFs and click the ingest button.
3. In the main area, type a question related to your PDFs and click “Ask”.
4. The app will retrieve relevant chunks from Weaviate and have the LLM answer based on that context.

## 6. Files overview

- `requirements.txt` – Python dependencies.
- `config.py` – Environment variables and basic configuration.
- `weaviate_utils.py` – Functions to connect to Weaviate and build a vector store.
- `ingest.py` – Scripts to ingest PDFs into Weaviate (directory-based and single-file).
- `rag_chain.py` – LangChain RAG chain definition and helper to answer questions.
- `app.py` – Streamlit UI for uploading PDFs and asking questions.

