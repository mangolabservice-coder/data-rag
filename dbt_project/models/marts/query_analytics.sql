-- query_analytics.sql  (mart — materialized as TABLE)
-- Aggregated query behaviour analytics.
-- Answers: "How often does retrieval succeed? What scores are typical?
--           Are certain questions always falling through to direct answer?"
--
-- This table is the feedback loop for RAG system improvement:
--   Low retrieval_rate      → RELEVANCE_THRESHOLD too high, or gaps in corpus
--   Low avg_rrf_score       → queries are semantically distant from indexed docs
--   High very_short_pct     → LLM is not generating full answers (prompt issue)

WITH daily AS (
    SELECT
        DATE_TRUNC('day', asked_at)::DATE          AS query_date,
        COUNT(*)                                    AS total_queries,
        SUM(retrieval_success::INT)                 AS docs_route_count,
        COUNT(*) - SUM(retrieval_success::INT)      AS direct_route_count,
        ROUND(AVG(rrf_score), 4)                   AS avg_rrf_score,
        ROUND(AVG(dense_score), 4)                 AS avg_dense_score,
        ROUND(AVG(answer_len), 0)                  AS avg_answer_len,
        ROUND(100.0 * SUM(retrieval_success::INT) / COUNT(*), 1)
                                                    AS retrieval_rate_pct,
        -- Response quality distribution
        COUNT(*) FILTER (WHERE response_quality_tier = 'very_short')  AS very_short_ct,
        COUNT(*) FILTER (WHERE response_quality_tier = 'short')       AS short_ct,
        COUNT(*) FILTER (WHERE response_quality_tier = 'medium')      AS medium_ct,
        COUNT(*) FILTER (WHERE response_quality_tier = 'long')        AS long_ct
    FROM {{ ref('stg_queries') }}
    GROUP BY DATE_TRUNC('day', asked_at)::DATE
)

SELECT
    query_date,
    total_queries,
    docs_route_count,
    direct_route_count,
    avg_rrf_score,
    avg_dense_score,
    avg_answer_len,
    retrieval_rate_pct,
    very_short_ct,
    short_ct,
    medium_ct,
    long_ct,
    -- Health signal: red flag if retrieval rate < 50%
    CASE WHEN retrieval_rate_pct < 50 THEN '⚠ low retrieval'
         WHEN retrieval_rate_pct < 75 THEN '⚡ moderate'
         ELSE '✅ healthy'
    END                                            AS health_signal
FROM daily
ORDER BY query_date DESC
