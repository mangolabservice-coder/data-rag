-- chunk_stats.sql  (mart — materialized as TABLE)
-- Aggregated chunk statistics per source file.
-- Answers: "What's indexed? How big are the chunks? What strategy was used?"
--
-- This is the primary operational dashboard table:
--   → Shows index coverage (which docs have how many chunks)
--   → Reveals chunking imbalances (one doc has 200 chunks, another has 2)
--   → Helps calibrate CHUNK_SIZE for future ingestion runs

SELECT
    source_file,
    file_ext,
    strategy,

    -- Coverage
    COUNT(*)                                         AS total_chunks,
    COUNT(DISTINCT run_id)                           AS ingestion_runs,

    -- Size distribution
    ROUND(AVG(char_count), 0)                        AS avg_chars,
    MIN(char_count)                                  AS min_chars,
    MAX(char_count)                                  AS max_chars,
    MEDIAN(char_count)                               AS median_chars,

    -- Size bucket breakdown (as JSON array for dashboard tools)
    COUNT(*) FILTER (WHERE size_bucket = 'tiny')     AS tiny_chunks,
    COUNT(*) FILTER (WHERE size_bucket = 'small')    AS small_chunks,
    COUNT(*) FILTER (WHERE size_bucket = 'medium')   AS medium_chunks,
    COUNT(*) FILTER (WHERE size_bucket = 'large')    AS large_chunks,
    COUNT(*) FILTER (WHERE size_bucket = 'oversized') AS oversized_chunks,

    -- Timestamps
    MIN(ingested_at)                                 AS first_ingested,
    MAX(ingested_at)                                 AS last_ingested

FROM {{ ref('stg_chunks') }}
GROUP BY source_file, file_ext, strategy
ORDER BY total_chunks DESC
