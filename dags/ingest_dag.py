"""
ingest_dag.py — Airflow pipeline for data-rag
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Framework used
──────────────
  Apache Airflow>=2.9  (TaskFlow API — @task decorator style)
    · @dag           — declares a Directed Acyclic Graph (DAG)
    · @task          — each Python function becomes an Airflow Task node
    · XCom           — automatic serialisation of return values between tasks
    · schedule       — cron or timedelta for recurring runs
    · on_failure_callback — alerting hook for production

What is Airflow and why does it matter here?
────────────────────────────────────────────
  "python ingest.py" runs fine on a laptop. In production you need:

    ① Scheduling  — re-index every night when new docs land in docs/
    ② Observability — see which step failed, when, with full logs
    ③ Retries     — automatically retry a failed embedding batch
    ④ Backfill    — re-run missed intervals if the server was down
    ⑤ Dependencies — "run dbt ONLY AFTER Qdrant upsert succeeded"
    ⑥ Alerting    — email/Slack when the pipeline errors

  Airflow gives you all of these through its UI and metadata database.
  This DAG models the exact same 5 steps as running ingest.py manually,
  but as a production-grade orchestrated pipeline.

DAG topology
────────────
  extract_documents
       │
       ▼
  chunk_documents
       │
       ▼
  embed_and_index  ──────────────┐
       │                         │
       ▼                         ▼
  write_metadata            (runs in parallel)
       │
       ▼
  run_dbt_transforms

How to run (one-time, local)
────────────────────────────
  pip install apache-airflow
  export AIRFLOW_HOME=$(pwd)/airflow_home
  airflow db init
  cp dags/ingest_dag.py $AIRFLOW_HOME/dags/
  airflow standalone                  # opens http://localhost:8080
  # Trigger the 'data_rag_ingest' DAG from the UI or:
  airflow dags trigger data_rag_ingest
"""

from __future__ import annotations

import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

# ── Make project root importable from the DAG ──────────────────────────────────
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ── Airflow imports (only needed when Airflow is installed) ────────────────────
try:
    from airflow.decorators import dag, task
    from airflow.operators.bash import BashOperator
    _AIRFLOW_AVAILABLE = True
except ImportError:
    _AIRFLOW_AVAILABLE = False

if not _AIRFLOW_AVAILABLE:
    raise RuntimeError(
        "Apache Airflow is not installed.\n"
        "Install it with: pip install apache-airflow\n"
        "Or run the pipeline directly: python ingest.py"
    )


# ── DAG definition ────────────────────────────────────────────────────────────

DEFAULT_ARGS = {
    "owner":            "data-rag",
    "retries":          2,
    "retry_delay":      timedelta(minutes=5),
    "email_on_failure": False,     # set True + configure smtp for alerts
}


@dag(
    dag_id="data_rag_ingest",
    description="Chunk, embed (dense+sparse), index to Qdrant, write DuckDB metadata, run dbt.",
    schedule=timedelta(hours=24),  # run daily; change to "@daily" or a cron string
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=DEFAULT_ARGS,
    tags=["rag", "qdrant", "duckdb", "dbt"],
)
def ingest_pipeline():
    """
    data-rag ingestion pipeline.
    Five tasks that mirror the steps in ingest.py but as Airflow nodes.
    """

    @task
    def extract_documents() -> list[dict]:
        """
        Step 1: Scan docs/ and load raw text from each file.
        Returns a list of {filename, text, char_count} dicts (XCom-serialisable).
        """
        from chunking import chunk_file
        docs_dir = _PROJECT_ROOT / "docs"
        doc_paths = [p for p in docs_dir.glob("**/*")
                     if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}]
        if not doc_paths:
            raise FileNotFoundError(f"No documents found in {docs_dir}")

        results = []
        for path in doc_paths:
            if path.suffix.lower() == ".pdf":
                from pypdf import PdfReader
                reader = PdfReader(str(path))
                text = "\n\n".join(pg.extract_text() or "" for pg in reader.pages)
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
            results.append({"filename": path.name, "text": text})

        print(f"Extracted {len(results)} document(s).")
        return results

    @task
    def chunk_documents(docs: list[dict]) -> list[dict]:
        """
        Step 2: Apply chunking strategy to each document.
        Returns a flat list of {text, source, chunk_idx, strategy, char_count}.
        """
        import os
        from chunking import chunk_text
        strategy = os.getenv("CHUNK_STRATEGY", "recursive")
        size     = int(os.getenv("CHUNK_SIZE",    "512"))
        overlap  = int(os.getenv("CHUNK_OVERLAP", "64"))

        all_chunks = []
        for doc in docs:
            chunks = chunk_text(doc["text"], doc["filename"],
                                strategy=strategy, size=size, overlap=overlap)
            all_chunks.extend([
                {"text": c.text, "source": c.source,
                 "chunk_idx": c.chunk_idx, "strategy": c.strategy,
                 "char_count": c.char_count}
                for c in chunks
            ])
        print(f"Produced {len(all_chunks)} chunks using strategy='{strategy}'.")
        return all_chunks

    @task
    def embed_and_index(chunks: list[dict]) -> str:
        """
        Step 3: Generate dense + sparse embeddings, upsert to Qdrant.
        Returns the run_id for downstream tasks.
        """
        import uuid
        from qdrant_client.models import PointStruct, SparseVector
        from embeddings import embed_batch_dense, embed_batch_sparse
        from config import QDRANT_COLLECTION, get_qdrant
        from ingest import ensure_collection

        run_id  = str(uuid.uuid4())[:8]
        client  = get_qdrant()
        ensure_collection(client)

        BATCH = 16
        texts = [c["text"] for c in chunks]

        for i in range(0, len(chunks), BATCH):
            batch_chunks = chunks[i:i+BATCH]
            batch_texts  = texts[i:i+BATCH]
            dense_embs   = embed_batch_dense(batch_texts)
            sparse_embs  = embed_batch_sparse(batch_texts)

            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    payload={**c, "run_id": run_id},
                    vector={
                        "dense":  d.vector,
                        "sparse": SparseVector(indices=s.indices, values=s.values),
                    },
                )
                for c, d, s in zip(batch_chunks, dense_embs, sparse_embs)
            ]
            client.upsert(collection_name=QDRANT_COLLECTION, points=points)

        print(f"Indexed {len(chunks)} chunks to Qdrant (run_id={run_id}).")
        return run_id

    @task
    def write_metadata(chunks: list[dict], run_id: str) -> None:
        """
        Step 4: Persist chunk metadata + run stats to DuckDB.
        """
        from datetime import datetime
        from chunking import Chunk
        from analytics import record_ingestion_run, write_chunks_to_duckdb

        chunk_objs = [
            Chunk(text=c["text"], source=c["source"], chunk_idx=c["chunk_idx"],
                  strategy=c["strategy"], char_count=c["char_count"])
            for c in chunks
        ]
        now = datetime.utcnow()
        write_chunks_to_duckdb(chunk_objs, run_id)
        record_ingestion_run(
            run_id=run_id, doc_count=len({c["source"] for c in chunks}),
            chunk_count=len(chunks), strategy=chunks[0]["strategy"] if chunks else "?",
            started_at=now, finished_at=datetime.utcnow(),
        )
        print(f"Metadata written to DuckDB (run_id={run_id}).")

    # Step 5: run dbt — after metadata is in DuckDB, refresh analytical models
    run_dbt = BashOperator(
        task_id="run_dbt_transforms",
        bash_command=(
            f"cd {_PROJECT_ROOT}/dbt_project && "
            "dbt run --profiles-dir . --project-dir ."
        ),
    )

    # ── Wire dependencies ──────────────────────────────────────────────────────
    docs   = extract_documents()
    chunks = chunk_documents(docs)
    run_id = embed_and_index(chunks)
    meta   = write_metadata(chunks, run_id)
    meta   >> run_dbt           # dbt runs after metadata is written


ingest_pipeline()
