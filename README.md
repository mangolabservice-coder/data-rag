# data-rag

**Hybrid Search Document Agent** — the most advanced member of the doc-agent family.

Homologous to `doc-agent` and `crewdspy-doc-agent`, but replaces the basic LlamaIndex
FAISS index with a production data stack:

| Layer | doc-agent | **data-rag** |
|---|---|---|
| Vector store | LlamaIndex FAISS (in-memory JSON) | **Qdrant** (Docker, persistent, hybrid) |
| Search type | Dense cosine similarity | **Hybrid: dense + BM25 sparse → RRF** |
| Chunking | LlamaIndex default (fixed 512) | **3 strategies**: recursive / semantic / fixed |
| Analytics | None | **DuckDB** — embedded columnar OLAP |
| Transforms | None | **dbt** — 5 SQL models, staging → marts |
| Pipeline orchestration | `python ingest.py` | **Airflow DAG** (production scheduling) |
| Storage format | JSON files | **Parquet** (Iceberg-ready export) |
| Orchestration | LangGraph | LangGraph (same) |

---

## Architecture

```
docs/
  │
  ▼
┌─────────────────────────────────────────────────────────┐
│  Ingestion Pipeline  (ingest.py  OR  Airflow DAG)       │
│                                                         │
│  1. extract_documents   — load .txt / .md / .pdf       │
│  2. chunk_documents     — recursive | semantic | fixed  │
│  3. embed_and_index     — dense (Ollama nomic-embed)    │
│                           sparse (fastembed BM25)       │
│                         → upsert to Qdrant              │
│  4. write_metadata      → DuckDB  raw.chunks            │
│                                   raw.ingestion_runs    │
│  5. run_dbt_transforms  → staging views + mart tables   │
└─────────────────────────────────────────────────────────┘
         │                        │
         ▼                        ▼
    Qdrant collection          DuckDB analytics.db
    (dense + sparse)           (chunk_stats, query_analytics)
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│  Query Agent  (LangGraph)                               │
│                                                         │
│  question → retrieve_node                               │
│               ├─ Prefetch(dense_vector, "dense", 20)   │
│               ├─ Prefetch(sparse_vector, "sparse", 20) │
│               └─ FusionQuery(RRF) → top 5              │
│             → score ≥ 0.20 → generate_node (RAG)       │
│             → score < 0.20 → direct_node  (general)    │
│             → log_node → DuckDB raw.query_log           │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start — Docker

```bash
cd data-rag
cp .env.example .env

# Add documents to index
cp /path/to/your/docs/* docs/

# Start Qdrant + Ollama + app
docker compose up --build
```

The entrypoint will:
1. Wait for Ollama and pull `llama3.2:3b` + `nomic-embed-text`
2. Wait for Qdrant to be healthy
3. Run ingestion (chunk → embed → Qdrant + DuckDB)
4. Run dbt transforms
5. Start the interactive agent

---

## Quick Start — Local

```bash
cd data-rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start Qdrant (Docker required for the server)
docker run -d -p 6333:6333 qdrant/qdrant

# Start Ollama locally (https://ollama.com)
ollama pull nomic-embed-text
ollama pull llama3.2:3b

# Configure
cp .env.example .env
# Edit .env: QDRANT_HOST=http://localhost:6333, OLLAMA_HOST=http://localhost:11434

# Add your documents
cp /path/to/your/docs docs/

# Ingest
python ingest.py

# Run dbt transforms
cd dbt_project && dbt run --profiles-dir . --project-dir . && cd ..

# Start agent
python main.py
```

---

## Chunking Strategies

```bash
# Default: recursive (best for general docs)
python ingest.py

# Semantic chunking (best for technical wikis)
python ingest.py --strategy semantic --chunk-size 768

# Fixed window (predictable, best for legal/financial)
python ingest.py --strategy fixed --chunk-size 512 --chunk-overlap 128
```

---

## DuckDB Analytics

```bash
# Show index stats + recent queries in the CLI
python main.py --stats

# Or query DuckDB directly with the CLI
duckdb data/analytics.db
```

```sql
-- In the DuckDB shell:
SELECT * FROM raw.chunks LIMIT 5;
SELECT * FROM raw.ingestion_runs;
SELECT * FROM raw.query_log ORDER BY asked_at DESC LIMIT 10;
```

---

## dbt Transforms

```bash
cd dbt_project
dbt run    --profiles-dir . --project-dir .    # run all 5 models
dbt test   --profiles-dir . --project-dir .    # run schema tests
dbt docs generate --profiles-dir . --project-dir .
dbt docs serve                                 # open lineage graph in browser
```

**Models produced:**

| Model | Type | Description |
|---|---|---|
| `stg_chunks` | view | Cleaned chunks with size_bucket classification |
| `stg_queries` | view | Cleaned query log with retrieval_success flag |
| `chunk_stats` | table | Chunks per source, size distribution |
| `source_distribution` | table | % of corpus per document |
| `query_analytics` | table | Daily retrieval rate + health signal |

---

## Airflow Pipeline (optional)

```bash
pip install apache-airflow

export AIRFLOW_HOME=$(pwd)/airflow_home
airflow db init
cp dags/ingest_dag.py $AIRFLOW_HOME/dags/
airflow standalone           # opens http://localhost:8080

# Trigger the DAG
airflow dags trigger data_rag_ingest
```

The DAG has 5 tasks in order:
```
extract_documents → chunk_documents → embed_and_index
                                            │
                                     write_metadata → run_dbt_transforms
```

---

## Apache Iceberg — Upgrade Path

```bash
# In the CLI
/parquet        # exports DuckDB tables to data/parquet/*.parquet

# Or programmatically
python main.py --export-parquet
```

Once Parquet files are in `data/parquet/`, register them as Iceberg tables:

```python
from pyiceberg.catalog.sql import SqlCatalog

catalog = SqlCatalog(
    "default",
    uri="sqlite:///data/iceberg_catalog.db",
    warehouse="data/iceberg_warehouse",
)
# catalog.create_table("analytics.chunks", schema=...) — see PyIceberg docs
```

This adds **time travel**, **schema evolution**, and **ACID transactions** on top of
the same Parquet files — no data migration needed.

---

## Hybrid Search — Calibrating the Threshold

RRF scores are lower than cosine similarity (typical range: 0.05–0.35).
The default threshold is `0.20`.

Calibrate by asking known questions and watching the score badge:

```
📄 from docs  (RRF score=0.278)  sources: data_engineering_primer.md
💡 general knowledge  (RRF score=0.089)
```

- Increasing `RELEVANCE_THRESHOLD` → fewer docs hits, fewer false positives
- Decreasing it → more docs hits, may surface irrelevant chunks

---

## Project Structure

```
data-rag/
├── docs/                     ← your documents go here
├── data/                     ← DuckDB + Parquet files (git-ignored)
├── config.py                 ← Qdrant + LLM configuration
├── chunking.py               ← 3 chunking strategies
├── embeddings.py             ← Ollama dense + fastembed BM25 sparse
├── ingest.py                 ← ingestion pipeline (chunk→embed→index)
├── analytics.py              ← DuckDB read/write helpers
├── graph.py                  ← LangGraph agent (hybrid search routing)
├── main.py                   ← CLI entry point
├── dbt_project/              ← dbt SQL models (5 models)
│   ├── models/staging/       ← stg_chunks, stg_queries (views)
│   └── models/marts/         ← chunk_stats, source_distribution, query_analytics (tables)
├── dags/
│   └── ingest_dag.py         ← Airflow DAG (5-task pipeline)
├── Dockerfile
├── docker-compose.yml        ← Qdrant + Ollama + app
└── entrypoint.sh
```

---

## Framework Comparison

| Concept | doc-agent | crewdspy-doc-agent | **data-rag** |
|---|---|---|---|
| Vector DB | LlamaIndex FAISS | LlamaIndex FAISS | **Qdrant** |
| Search | Dense cosine | Dense cosine | **Hybrid (RRF)** |
| Chunking | Fixed default | Fixed default | **3 configurable strategies** |
| Analytics | None | None | **DuckDB + dbt** |
| Pipeline scheduling | Manual script | Manual script | **Airflow DAG** |
| Storage format | JSON | JSON | **Parquet → Iceberg path** |
| Agents | LangGraph | CrewAI + DSPy | **LangGraph** |
