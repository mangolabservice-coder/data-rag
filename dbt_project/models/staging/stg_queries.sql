-- stg_queries.sql
-- Staging model: clean and enrich raw query log records.
-- Joins back to stg_chunks implicitly via run analytics.
--
-- Adds computed fields:
--   response_quality_tier  — rough bucketing of answer length as quality proxy
--   retrieval_success      — whether retrieval actually found something (docs route)

SELECT
    query_id,
    question,
    -- Trim whitespace from questions
    TRIM(question)                                       AS question_clean,
    -- Word count as proxy for question complexity
    ARRAY_LENGTH(STR_SPLIT(TRIM(question), ' '))        AS question_word_count,
    route,
    ROUND(dense_score, 4)                               AS dense_score,
    ROUND(rrf_score,   4)                               AS rrf_score,
    answer_len,
    -- Tier the answer length as a rough quality signal
    CASE
        WHEN answer_len <   50 THEN 'very_short'
        WHEN answer_len <  200 THEN 'short'
        WHEN answer_len <  600 THEN 'medium'
        WHEN answer_len < 1500 THEN 'long'
        ELSE 'very_long'
    END                                                 AS response_quality_tier,
    -- Did retrieval actually route to docs (meaning relevant chunks found)?
    CASE WHEN route = 'docs' THEN TRUE ELSE FALSE END   AS retrieval_success,
    asked_at::TIMESTAMP                                 AS asked_at
FROM raw.query_log
WHERE query_id IS NOT NULL
