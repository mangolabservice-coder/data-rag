"""
analytics.py — DuckDB analytics layer
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  DuckDB          duckdb>=0.10.0
                    · Embedded, in-process columnar OLAP database
                    · No server needed — the .db file IS the database
                    · Reads/writes Parquet natively (foundation for Iceberg)
                    · Sub-second aggregations over millions of rows in-process

What's new vs. doc-agent
─────────────────────────
  doc-agent stored nothing about ingestion or queries. You had no way to
  answer: "How many chunks came from each document?" or "What questions
  are users asking most often?"

  data-rag adds a full analytical layer using DuckDB:

    raw.chunks         ← every chunk: source, size, strategy, run_id
    raw.ingestion_runs ← pipeline run history: when, how many docs/chunks
    raw.query_log      ← every user question: score, route, answer length

  dbt then transforms these raw tables into clean analytical views:

    marts.chunk_stats         ← chunks per source, avg size, etc.
    marts.source_distribution ← document coverage breakdown
    marts.query_analytics     ← most common queries, avg scores, route mix

  This is the data engineering layer that makes production RAG systems
  observable and improvable over time.

Why DuckDB (not PostgreSQL)?
─────────────────────────────
  DuckDB runs IN-PROCESS — no server, no network, no configuration.
  It's ideal for analytics on a single machine:
    - 10–100× faster than SQLite for aggregation queries
    - Native Parquet/Arrow read-write (same format as Apache Iceberg)
    - Full SQL: window functions, PIVOT, LIST_AGG, JSON functions
    - Integrates with pandas and polars dataframes natively

  The Parquet export in this file is the first step toward Apache Iceberg:
  Iceberg is just Parquet files + a metadata catalog on top.

Apache Iceberg connection
─────────────────────────
  After writing Parquet files via DuckDB, a PyIceberg catalog can wrap
  them to add ACID transactions, schema evolution, time travel, and
  partition pruning. The Parquet files ARE the data — Iceberg just adds
  a metadata layer on top. To upgrade:

    from pyiceberg.catalog.sql import SqlCatalog
    catalog = SqlCatalog("default", uri="sqlite:///data/iceberg.db",
                         warehouse="data/iceberg_warehouse")
    catalog.create_table("analytics.chunks", schema=chunks_schema)
    # ... write via arrow table from DuckDB export
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb

from chunking import Chunk
from config import DUCKDB_PATH


# ── Schema bootstrap ──────────────────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.chunks (
    chunk_id    VARCHAR PRIMARY KEY,
    run_id      VARCHAR,
    source      VARCHAR,
    chunk_idx   INTEGER,
    strategy    VARCHAR,
    char_count  INTEGER,
    text        VARCHAR,
    ingested_at TIMESTAMP DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS raw.ingestion_runs (
    run_id      VARCHAR PRIMARY KEY,
    doc_count   INTEGER,
    chunk_count INTEGER,
    strategy    VARCHAR,
    started_at  TIMESTAMP,
    finished_at TIMESTAMP,
    duration_s  DOUBLE
);

CREATE TABLE IF NOT EXISTS raw.query_log (
    query_id    VARCHAR PRIMARY KEY,
    question    VARCHAR,
    route       VARCHAR,
    dense_score DOUBLE,
    rrf_score   DOUBLE,
    answer_len  INTEGER,
    asked_at    TIMESTAMP DEFAULT current_timestamp
);
"""


def _conn() -> duckdb.DuckDBPyConnection:
    DUCKDB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(DUCKDB_PATH))
    conn.execute(_SCHEMA_SQL)
    return conn


# ── Write functions (called by ingest.py + graph.py) ─────────────────────────

def write_chunks_to_duckdb(chunks: list[Chunk], run_id: str) -> None:
    """Persist all chunk metadata to raw.chunks for analytical queries."""
    import uuid
    conn = _conn()
    rows = [
        (str(uuid.uuid4()), run_id, c.source, c.chunk_idx,
         c.strategy, c.char_count, c.text[:500])   # truncate text to 500 chars
        for c in chunks
    ]
    conn.executemany(
        "INSERT OR IGNORE INTO raw.chunks "
        "(chunk_id, run_id, source, chunk_idx, strategy, char_count, text) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.close()


def record_ingestion_run(
    run_id: str,
    doc_count: int,
    chunk_count: int,
    strategy: str,
    started_at: datetime,
    finished_at: datetime,
) -> None:
    """Log ingestion pipeline run stats to raw.ingestion_runs."""
    duration = (finished_at - started_at).total_seconds()
    conn = _conn()
    conn.execute(
        "INSERT OR IGNORE INTO raw.ingestion_runs "
        "(run_id, doc_count, chunk_count, strategy, started_at, finished_at, duration_s) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [run_id, doc_count, chunk_count, strategy,
         started_at, finished_at, duration],
    )
    conn.close()


def log_query(
    question: str,
    route: str,
    dense_score: float,
    rrf_score: float,
    answer: str,
) -> None:
    """Append a user query + result to raw.query_log."""
    import uuid
    conn = _conn()
    conn.execute(
        "INSERT INTO raw.query_log "
        "(query_id, question, route, dense_score, rrf_score, answer_len) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [str(uuid.uuid4()), question, route,
         dense_score, rrf_score, len(answer)],
    )
    conn.close()


# ── Read / report functions (called by main.py) ───────────────────────────────

def chunk_stats() -> list[dict]:
    """Chunks per source, avg size — overview of what's indexed."""
    conn = _conn()
    rows = conn.execute("""
        SELECT source,
               COUNT(*)                  AS chunk_count,
               ROUND(AVG(char_count), 0) AS avg_chars,
               SUM(char_count)           AS total_chars,
               MAX(strategy)             AS strategy
        FROM   raw.chunks
        GROUP  BY source
        ORDER  BY chunk_count DESC
    """).fetchall()
    conn.close()
    cols = ["source", "chunk_count", "avg_chars", "total_chars", "strategy"]
    return [dict(zip(cols, r)) for r in rows]


def recent_queries(n: int = 10) -> list[dict]:
    """Most recent n queries from query_log."""
    conn = _conn()
    rows = conn.execute(f"""
        SELECT question, route,
               ROUND(rrf_score, 3) AS rrf_score,
               asked_at
        FROM   raw.query_log
        ORDER  BY asked_at DESC
        LIMIT  {n}
    """).fetchall()
    conn.close()
    cols = ["question", "route", "rrf_score", "asked_at"]
    return [dict(zip(cols, r)) for r in rows]


def export_parquet(out_dir: str = "data/parquet") -> None:
    """
    Export DuckDB tables to Parquet files.
    This is the bridge to Apache Iceberg: Parquet is Iceberg's physical
    storage format. Once exported, PyIceberg can register these files
    as Iceberg tables with full ACID + time-travel support.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    conn = _conn()
    for table in ["raw.chunks", "raw.ingestion_runs", "raw.query_log"]:
        fname = table.replace(".", "_") + ".parquet"
        conn.execute(f"COPY {table} TO '{out / fname}' (FORMAT PARQUET)")
    conn.close()
    print(f"✅ Parquet files exported to {out}/")
    print("   Next step: register with PyIceberg catalog for time-travel & ACID.")
