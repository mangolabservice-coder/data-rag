-- source_distribution.sql  (mart — materialized as TABLE)
-- Shows the share of the knowledge base contributed by each document.
-- Answers: "Is the index dominated by one document?"
--
-- Production use: detect corpus imbalance. If one source has 80% of chunks,
-- retrieval will be biased toward that source regardless of relevance.
-- Solution: re-chunk imbalanced sources or apply source-level score dampening.

WITH base AS (
    SELECT
        source_file,
        file_ext,
        COUNT(*) AS chunk_count,
        SUM(char_count) AS total_chars
    FROM {{ ref('stg_chunks') }}
    GROUP BY source_file, file_ext
),

totals AS (
    SELECT
        SUM(chunk_count) AS grand_total_chunks,
        SUM(total_chars) AS grand_total_chars
    FROM base
)

SELECT
    b.source_file,
    b.file_ext,
    b.chunk_count,
    b.total_chars,

    -- Share of the overall knowledge base (%)
    ROUND(100.0 * b.chunk_count / t.grand_total_chunks, 2) AS pct_of_chunks,
    ROUND(100.0 * b.total_chars  / t.grand_total_chars,  2) AS pct_of_chars,

    -- Running total (useful for building coverage visualisations)
    SUM(b.chunk_count) OVER (ORDER BY b.chunk_count DESC
                             ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                                                           AS cumulative_chunks,

    -- Flag imbalanced sources (> 50% of the corpus)
    CASE WHEN 100.0 * b.chunk_count / t.grand_total_chunks > 50
         THEN '⚠ dominant source'
         ELSE 'ok'
    END                                                    AS balance_flag

FROM base b
CROSS JOIN totals t
ORDER BY b.chunk_count DESC
