SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT model_group AS resource_id,
    COALESCE(SUM(spend) FILTER (WHERE date = $1), 0)::float8 AS spend,
    COALESCE(SUM(spend) FILTER (WHERE date < $1), 0)::float8 AS base_spend,
    COALESCE(SUM(request_count) FILTER (WHERE date = $1), 0)::bigint AS requests,
    COALESCE(SUM(request_count) FILTER (WHERE date < $1), 0)::bigint AS base_requests,
    COALESCE(SUM(failed_requests) FILTER (WHERE date = $1), 0)::bigint AS failed,
    COALESCE(SUM(failed_requests) FILTER (WHERE date < $1), 0)::bigint AS base_failed,
    COALESCE(SUM(total_response_time_ms) FILTER (WHERE date = $1), 0)::bigint AS response_ms,
    COALESCE(SUM(timed_requests) FILTER (WHERE date = $1), 0)::bigint AS timed,
    COALESCE(SUM(total_response_time_ms) FILTER (WHERE date < $1), 0)::bigint AS base_response_ms,
    COALESCE(SUM(timed_requests) FILTER (WHERE date < $1), 0)::bigint AS base_timed,
    COUNT(DISTINCT date) FILTER (WHERE date < $1 AND request_count > 0) AS active_days,
    COUNT(DISTINCT date) FILTER (WHERE date < $1 AND timed_requests > 0) AS timed_days
FROM "LiteLLM_DailyModelUsage"
WHERE date BETWEEN $2 AND $1 AND model_group > $4 AND ($5::text IS NULL OR model_group <= $5) AND model_group <> '' AND octet_length(model_group) <= 1024 GROUP BY model_group ORDER BY model_group
LIMIT $3::int
) AS result
