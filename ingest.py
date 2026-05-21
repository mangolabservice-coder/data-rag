"""
ingest.py — full ingestion pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  Qdrant          qdrant-client
                    · QdrantClient          — connection to Qdrant server
                    · VectorParams          — dense vector config (768-dim, cosine)
                    · SparseVectorParams    — sparse vector config (BM25)
                    · PointStruct           — one indexable record (id + vectors + payload)
                    · SparseVector          — {indices: [...], values: [...]} format

  embeddings.py   embed_batch_dense() / embed_batch_sparse()
                    · Generates BOTH dense (Ollama) and sparse (fastembed BM25)
                      vectors for each chunk in batches

  chunking.py     chunk_file()
                    · Applies the configured chunking strategy to each document

  analytics.py    write_chunks_to_duckdb() / record_ingestion_run()
                    · Stores chunk metadata and pipeline run info in DuckDB

Pipeline: docs/ → chunk → embed → Qdrant (dense + sparse) + DuckDB (metadata)
──────────────────────────────────────────────────────────────────────────────
  This is the same "step 1: build index" from doc-agent, but massively upgraded:

  doc-agent:
    load_data() → VectorStoreIndex (FAISS, cosine only) → JSON files

  data-rag:
    load_docs → chunk (3 strategies) → embed_dense + embed_sparse
             → Qdrant (named vectors: dense + sparse)  ← production vector DB
             → DuckDB (chunk metadata + run stats)      ← analytical layer

Usage
─────
  python ingest.py                  # index all docs in docs/
  python ingest.py --strategy semantic --chunk-size 768
"""

import argparse
import uuid
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.progress import track

from analytics import record_ingestion_run, write_chunks_to_duckdb
from chunking import Chunk, chunk_file
from config import (
    CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY,
    DENSE_DIM, DOCS_DIR, QDRANT_COLLECTION, get_qdrant,
)
from embeddings import embed_batch_dense, embed_batch_sparse

console = Console()

BATCH_SIZE = 16   # chunks per embedding batch (balance speed vs. memory)


# ── Qdrant collection setup ───────────────────────────────────────────────────

def ensure_collection(client) -> None:
    """
    Create the Qdrant collection if it doesn't exist.
    Configures TWO vector spaces:
      'dense'  → 768-dim float32, cosine distance (nomic-embed-text)
      'sparse' → BM25 term weights, dot product (Qdrant/bm25 from fastembed)
    """
    from qdrant_client.models import (
        Distance, SparseIndexParams, SparseVectorParams, VectorParams,
    )

    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION in existing:
        console.print(f"   Collection [cyan]{QDRANT_COLLECTION}[/] already exists.")
        return

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config={
            "dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False)   # keep in RAM for speed
            ),
        },
    )
    console.print(f"   ✅ Created collection [cyan]{QDRANT_COLLECTION}[/] "
                  f"(dense={DENSE_DIM}d + sparse BM25).")


# ── Upsert helpers ────────────────────────────────────────────────────────────

def _upsert_batch(client, chunks: list[Chunk], run_id: str) -> None:
    from qdrant_client.models import PointStruct, SparseVector

    texts = [c.text for c in chunks]
    dense_embs  = embed_batch_dense(texts)
    sparse_embs = embed_batch_sparse(texts)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            payload={
                "text":       c.text,
                "source":     c.source,
                "chunk_idx":  c.chunk_idx,
                "strategy":   c.strategy,
                "char_count": c.char_count,
                "run_id":     run_id,
                "ingested_at": datetime.utcnow().isoformat(),
            },
            vector={
                "dense":  d.vector,
                "sparse": SparseVector(indices=s.indices, values=s.values),
            },
        )
        for c, d, s in zip(chunks, dense_embs, sparse_embs)
    ]
    client.upsert(collection_name=QDRANT_COLLECTION, points=points)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    strategy: str = CHUNK_STRATEGY,
    size:     int = CHUNK_SIZE,
    overlap:  int = CHUNK_OVERLAP,
) -> dict:
    """
    Full ingestion pipeline.
    Returns a summary dict for Airflow / programmatic callers.
    """
    run_id     = str(uuid.uuid4())[:8]
    started_at = datetime.utcnow()

    console.rule(f"[bold cyan]data-rag ingestion[/]  run_id={run_id}")

    # ── 1. Load documents ─────────────────────────────────────────────────────
    doc_paths = list(DOCS_DIR.glob("**/*"))
    doc_paths = [p for p in doc_paths if p.is_file()
                 and p.suffix.lower() in {".txt", ".md", ".pdf"}]

    if not doc_paths:
        raise FileNotFoundError(f"No documents found in {DOCS_DIR}/")

    console.print(f"📄 Found {len(doc_paths)} file(s) in {DOCS_DIR}/")

    # ── 2. Chunk ──────────────────────────────────────────────────────────────
    all_chunks: list[Chunk] = []
    for path in doc_paths:
        chunks = chunk_file(path, strategy=strategy, size=size, overlap=overlap)
        all_chunks.extend(chunks)
        console.print(f"   [dim]{path.name}[/] → {len(chunks)} chunks")

    console.print(f"\n✂️  Total chunks: [bold]{len(all_chunks)}[/] "
                  f"(strategy=[yellow]{strategy}[/], "
                  f"size={size}, overlap={overlap})")

    # ── 3. Connect to Qdrant + ensure collection ──────────────────────────────
    client = get_qdrant()
    ensure_collection(client)

    # ── 4. Embed + upsert in batches ──────────────────────────────────────────
    console.print("\n🔢 Embedding + indexing chunks (dense + sparse)...")
    batches = [all_chunks[i:i+BATCH_SIZE]
               for i in range(0, len(all_chunks), BATCH_SIZE)]

    for batch in track(batches, description="Uploading to Qdrant"):
        _upsert_batch(client, batch, run_id)

    # ── 5. Write metadata to DuckDB ───────────────────────────────────────────
    console.print("\n🦆 Writing metadata to DuckDB...")
    write_chunks_to_duckdb(all_chunks, run_id)
    record_ingestion_run(
        run_id=run_id,
        doc_count=len(doc_paths),
        chunk_count=len(all_chunks),
        strategy=strategy,
        started_at=started_at,
        finished_at=datetime.utcnow(),
    )

    console.print(f"\n✅ Ingestion complete. "
                  f"{len(all_chunks)} chunks in Qdrant + DuckDB.")

    return {
        "run_id":      run_id,
        "doc_count":   len(doc_paths),
        "chunk_count": len(all_chunks),
        "strategy":    strategy,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into data-rag.")
    parser.add_argument("--strategy", default=CHUNK_STRATEGY,
                        choices=["recursive", "semantic", "fixed"])
    parser.add_argument("--chunk-size",    type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args()

    run_pipeline(
        strategy=args.strategy,
        size=args.chunk_size,
        overlap=args.chunk_overlap,
    )
