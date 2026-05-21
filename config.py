"""
config.py — unified configuration
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  Qdrant          qdrant-client
                    · QdrantClient    — connects to Qdrant vector DB server
                    · Collection config references dense + sparse vector params

  LangChain       langchain-ollama / langchain-openai
                    · ChatOllama / ChatOpenAI — generation LLM

What's new vs. doc-agent
─────────────────────────
  doc-agent:  one LlamaIndex Settings block (LLM + embed in one place)
  data-rag:   THREE separate client configurations:
    1. get_llm()          → LangChain LLM for generation (LangGraph nodes)
    2. get_qdrant()       → Qdrant client for vector storage + hybrid search
    3. EMBED/LLM config   → read by embeddings.py (Ollama + fastembed)

  This reflects production reality: LLM and vector DB are separate services
  with separate clients, connection pools, and failure modes.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR   = Path(__file__).parent

# ── LLM ──────────────────────────────────────────────────────────────────────
PROVIDER       = os.getenv("LLM_PROVIDER",  "ollama")
OLLAMA_HOST    = os.getenv("OLLAMA_HOST",   "http://localhost:11434")
LLM_MODEL      = os.getenv("LLM_MODEL",     "llama3.2:3b")
EMBED_MODEL    = os.getenv("EMBED_MODEL",   "nomic-embed-text")
DENSE_DIM      = 768        # nomic-embed-text output dimension

# ── Qdrant ───────────────────────────────────────────────────────────────────
QDRANT_HOST       = os.getenv("QDRANT_HOST",       "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "docs")

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_STRATEGY = os.getenv("CHUNK_STRATEGY", "recursive")  # recursive|semantic|fixed
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE",    "512"))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", "64"))

# ── Routing ───────────────────────────────────────────────────────────────────
# RRF scores are 0.0–1.0 but typically much lower than cosine similarity.
# A score of 0.20 is a reasonable threshold for RRF-fused hybrid results.
RELEVANCE_THRESHOLD = float(os.getenv("RELEVANCE_THRESHOLD", "0.20"))

# ── Analytics ────────────────────────────────────────────────────────────────
DUCKDB_PATH = BASE_DIR / os.getenv("DUCKDB_PATH", "data/analytics.db")
DOCS_DIR    = BASE_DIR / "docs"


# ── Client factories ─────────────────────────────────────────────────────────

def get_llm():
    """LangChain chat model used by LangGraph generation nodes."""
    if PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=0)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def get_qdrant():
    """
    Qdrant client connected to the configured host.
    In Docker: http://qdrant:6333
    Locally:   http://localhost:6333
    """
    from qdrant_client import QdrantClient
    return QdrantClient(url=QDRANT_HOST)
