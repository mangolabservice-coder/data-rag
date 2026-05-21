-- stg_chunks.sql
-- Staging model: clean and normalise raw chunk records.
-- Materialized as VIEW (no data copy — just a transformation definition).
--
-- What dbt does here:
--   raw.chunks (written by ingest.py via DuckDB) 
--   → stg_chunks (clean types, renamed columns, computed fields)
--
-- This is the "bronze → silver" step in the Medallion Architecture:
--   Bronze  = raw.chunks    (as ingested, minimal processing)
--   Silver  = stg_chunks    (cleaned, typed, business-friendly names)
--   Gold    = marts.*       (aggregated, ready for dashboards / queries)

SELECT
    chunk_id,
    run_id,
    -- Normalise source to just the filename, strip path if present
    REGEXP_REPLACE(source, '^.*/([^/]+)$', '\1')        AS source_file,
    -- Derive extension for file-type breakdown
    LOWER(REGEXP_EXTRACT(source, '\.([a-zA-Z0-9]+)$', 1)) AS file_ext,
    chunk_idx,
    strategy,
    char_count,
    -- Size bucket: classify chunks into size tiers
    CASE
        WHEN char_count <  200 THEN 'tiny'
        WHEN char_count <  400 THEN 'small'
        WHEN char_count <  600 THEN 'medium'
        WHEN char_count < 1000 THEN 'large'
        ELSE 'oversized'
    END                                                  AS size_bucket,
    COALESCE(text, '')                                   AS text_preview,
    ingested_at::TIMESTAMP                               AS ingested_at
FROM raw.chunks
WHERE chunk_id IS NOT NULL
  AND char_count > 0
