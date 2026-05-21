"""
embeddings.py — dual embedding pipeline (dense + sparse)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  Ollama          ollama>=0.2.0
                    · Direct HTTP client to Ollama's /api/embed endpoint
                    · Produces DENSE embeddings (768-dim float vectors)
                    · Used for semantic similarity in Qdrant's dense index

  fastembed       fastembed>=0.3.6
                    · SparseTextEmbedding("Qdrant/bm25")
                    · Produces SPARSE BM25 embeddings (indices + values)
                    · Used for keyword/term matching in Qdrant's sparse index

What is Hybrid Search?
──────────────────────
  Hybrid search combines TWO retrieval signals for the same query:

    Dense (semantic):   "machine learning" matches "deep learning", "neural nets"
    Sparse (BM25):      "machine learning" matches "machine learning" (exact term)

  Each signal retrieves a candidate list. Qdrant then fuses them using
  Reciprocal Rank Fusion (RRF), which combines rankings without needing
  to normalize scores across different scales:

    RRF(d) = Σ  1 / (k + rank_i(d))   where k=60 (Qdrant default)

  RRF rewards documents that rank highly in BOTH lists — the true sweet
  spot of hybrid search. A document relevant in both semantic and keyword
  space gets a much higher combined score than one relevant in only one.

  Why this beats pure vector search:
    - BM25 handles proper nouns, codes, IDs, version numbers reliably
    - Dense handles paraphrasing, synonyms, conceptual queries
    - Together they cover the full retrieval space

What's new vs. doc-agent
─────────────────────────
  doc-agent: ONE embedding (nomic-embed-text via LlamaIndex) → cosine similarity
  data-rag:  TWO embeddings per chunk:
               Dense  → nomic-embed-text (Ollama)  → semantic retrieval
               Sparse → Qdrant/bm25 (fastembed)    → keyword retrieval
             Combined via RRF in Qdrant at query time → hybrid search
"""

from __future__ import annotations

from dataclasses import dataclass

import ollama as _ollama
from config import EMBED_MODEL, OLLAMA_HOST


@dataclass
class DenseEmbedding:
    vector: list[float]     # 768-dimensional float vector


@dataclass
class SparseEmbedding:
    indices: list[int]      # term IDs (vocabulary positions)
    values:  list[float]    # BM25 term weights


# ── Singleton: lazy-load the sparse encoder once ──────────────────────────────
_sparse_encoder = None

def _get_sparse_encoder():
    global _sparse_encoder
    if _sparse_encoder is None:
        from fastembed import SparseTextEmbedding
        # Qdrant/bm25 is a ~10 MB model — downloads once, cached in ~/.cache/fastembed
        _sparse_encoder = SparseTextEmbedding(model_name="Qdrant/bm25")
    return _sparse_encoder


# ── Public API ────────────────────────────────────────────────────────────────

def embed_dense(text: str) -> DenseEmbedding:
    """
    Generate a dense embedding via Ollama (nomic-embed-text by default).
    Returns a 768-dimensional float vector for cosine similarity search.
    """
    client = _ollama.Client(host=OLLAMA_HOST)
    response = client.embed(model=EMBED_MODEL, input=text)
    return DenseEmbedding(vector=response.embeddings[0])


def embed_sparse(text: str) -> SparseEmbedding:
    """
    Generate a sparse BM25 embedding via fastembed.
    Returns indices (vocabulary term IDs) and values (BM25 term weights).
    Only non-zero terms are stored — this is what makes it 'sparse'.
    """
    encoder = _get_sparse_encoder()
    result  = list(encoder.embed([text]))[0]
    return SparseEmbedding(
        indices=result.indices.tolist(),
        values=result.values.tolist(),
    )


def embed_batch_dense(texts: list[str]) -> list[DenseEmbedding]:
    """Batch dense embedding — more efficient than one-by-one for large corpora."""
    client   = _ollama.Client(host=OLLAMA_HOST)
    response = client.embed(model=EMBED_MODEL, input=texts)
    return [DenseEmbedding(vector=v) for v in response.embeddings]


def embed_batch_sparse(texts: list[str]) -> list[SparseEmbedding]:
    """Batch sparse embedding — fastembed processes in batches internally."""
    encoder = _get_sparse_encoder()
    results = list(encoder.embed(texts))
    return [SparseEmbedding(indices=r.indices.tolist(), values=r.values.tolist())
            for r in results]
