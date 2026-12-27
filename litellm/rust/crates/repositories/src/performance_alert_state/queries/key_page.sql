SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT api_key AS resource_id,
    COALESCE(SUM(spend) FILTER (WHERE date = $1), 0)::float8 AS spend,
    COALESCE(SUM(spend) FILTER (WHERE date < $1), 0)::float8 AS base_spend,
    COALESCE(SUM(api_requests) FILTER (WHERE date = $1), 0)::bigint AS requests,
    COALESCE(SUM(api_requests) FILTER (WHERE date < $1), 0)::bigint AS base_requests,
    COALESCE(SUM(failed_requests) FILTER (WHERE date = $1), 0)::bigint AS failed,
    COALESCE(SUM(failed_requests) FILTER (WHERE date < $1), 0)::bigint AS base_failed,
    COALESCE(SUM(total_response_time_ms) FILTER (WHERE date = $1), 0)::bigint AS response_ms,
    COALESCE(SUM(timed_requests) FILTER (WHERE date = $1), 0)::bigint AS timed,
    COALESCE(SUM(total_response_time_ms) FILTER (WHERE date < $1), 0)::bigint AS base_response_ms,
    COALESCE(SUM(timed_requests) FILTER (WHERE date < $1), 0)::bigint AS base_timed,
    COUNT(DISTINCT date) FILTER (WHERE date < $1 AND api_requests > 0) AS active_days,
    COUNT(DISTINCT date) FILTER (WHERE date < $1 AND timed_requests > 0) AS timed_days
FROM "LiteLLM_DailyUserSpend"
WHERE date BETWEEN $2 AND $1 AND api_key > $4 AND ($5::text IS NULL OR api_key <= $5) AND api_key <> '' AND octet_length(api_key) <= 1024 AND api_key ~ '^[0-9a-f]{64}$' GROUP BY api_key ORDER BY api_key
LIMIT $3::int
) AS result
