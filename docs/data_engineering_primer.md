# Data Engineering Primer for AI Systems

## Vector Databases

Vector databases are purpose-built storage systems for high-dimensional embeddings.
Unlike relational databases that excel at exact matches, vector databases are optimised
for approximate nearest-neighbour (ANN) search — finding the K most similar vectors
to a query vector in milliseconds, even across billions of entries.

### Qdrant

Qdrant is an open-source vector database written in Rust. Key features:
- Named vector spaces: store dense AND sparse vectors for the same record
- Hybrid search with RRF (Reciprocal Rank Fusion) built in server-side
- Filterable payload fields — combine vector search with metadata filters
- On-disk index option for corpora too large for RAM
- Available as Docker image or Qdrant Cloud (managed service)

### ChromaDB

ChromaDB is an embedded vector database for prototyping:
- Runs in-process (no server) or as a Docker service
- Simpler API than Qdrant — good for notebooks and quick experiments
- Supports persistent or ephemeral storage
- Less performant than Qdrant at scale (millions of vectors)

Use ChromaDB for local experimentation; use Qdrant for production workloads.

## Chunking Strategies

Chunking is the process of splitting long documents into smaller segments
before embedding. Chunk quality directly determines retrieval quality.

### Recursive Character Splitting

The most widely used approach (LangChain RecursiveCharacterTextSplitter):
1. Try to split on paragraph boundaries (\n\n) first
2. Fall back to sentence boundaries (\n)
3. Then word boundaries (space)
4. Finally character boundaries

This preserves semantic coherence as long as possible within the size budget.

### Semantic Chunking

Split on paragraph boundaries only, then merge consecutive paragraphs
until reaching the target size. Ideal for technical documentation where
each paragraph covers one concept.

### Fixed-Size Chunking

Simple sliding window with character-level precision.
Predictable chunk sizes, highest overlap configurability.
Best for dense prose like legal or financial documents.

## Hybrid Search

Hybrid search combines two fundamentally different retrieval signals:

**Dense retrieval (semantic):** A transformer model encodes both query and document
into the same high-dimensional space. Cosine similarity finds semantically related
content even without keyword overlap.

**Sparse retrieval (BM25):** A classical term-frequency weighted inverse-document-
frequency approach. Exact keyword matches get the highest scores.

Neither alone is sufficient:
- Dense misses proper nouns, model names, version numbers, codes
- Sparse misses paraphrasing, synonyms, conceptual queries

Combining them via Reciprocal Rank Fusion (RRF) covers both gaps:

    RRF_score(doc) = Σ  1 / (k + rank_i(doc))

where k=60 is a stabilisation constant and rank_i is the position in each result list.
A document ranked #1 in both lists scores approximately 1/61 + 1/61 ≈ 0.033.
A document ranked #1 in only one list scores approximately 0.016.
This 2× advantage naturally surfaces documents relevant in both modalities.

## DuckDB

DuckDB is an embedded OLAP database that runs in-process (no server needed).
It is to analytics what SQLite is to transactional workloads.

Key capabilities:
- Column-oriented storage: 10–100× faster than SQLite for aggregation queries
- Native Parquet read/write: critical bridge to Apache Iceberg
- Full SQL: window functions, LIST_AGG, PIVOT, JSON functions, regex
- Zero-copy integration with pandas and polars dataframes
- Parallel query execution using all CPU cores

In data-rag, DuckDB stores ingestion metadata and query logs, enabling
dbt to run analytical transforms without any external database service.

## Apache Iceberg

Apache Iceberg is a table format specification (not a database or storage engine).
It sits on top of Parquet files and adds:

1. **ACID transactions**: multiple writers without corruption
2. **Schema evolution**: add/rename/drop columns without rewriting data
3. **Time travel**: query the table as it was at any past timestamp
4. **Partition evolution**: change partition strategy without rewriting data
5. **Incremental reads**: only read new files since a snapshot

The Parquet files exported by DuckDB in data-rag are the physical storage layer.
Registering them with a PyIceberg catalog adds the Iceberg metadata layer on top —
this is the upgrade path from DuckDB analytics to a full data lakehouse.

## dbt (data build tool)

dbt is a SQL-first transformation framework:
- Write SELECT statements; dbt handles CREATE TABLE/VIEW and dependency order
- `ref()` function builds the DAG of model dependencies automatically
- Tests (unique, not_null, accepted_values) run against the output tables
- Lineage graph shows data flow from source to mart in the UI

In data-rag, dbt transforms raw DuckDB tables (written by ingest.py) into
clean staging views and aggregated mart tables for analytics dashboards.

## Apache Airflow

Airflow is a Python-based workflow orchestration platform:
- Define pipelines as DAGs (Directed Acyclic Graphs) in Python
- The @dag and @task decorators (TaskFlow API) turn Python functions into nodes
- The scheduler executes tasks in dependency order, with retries and alerting
- The web UI shows run history, logs, task duration, and failure details

In data-rag, the Airflow DAG (`dags/ingest_dag.py`) orchestrates the same
5 steps as running `python ingest.py` manually, but on a schedule with
production-grade monitoring and retry logic.
