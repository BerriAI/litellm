WITH rows AS MATERIALIZED (
    SELECT * FROM jsonb_to_recordset($1) AS x(
        date text, category text, route text, status_code int,
        successful_requests bigint, failed_requests bigint
    )
), failed AS (
    INSERT INTO "LiteLLM_DailyGatewayFailedRequests" AS f
        (date, category, route, status_code, failed_requests, updated_at)
    SELECT date, category, route, status_code, failed_requests, NOW() AT TIME ZONE 'UTC'
    FROM rows
    WHERE status_code IS NOT NULL AND failed_requests > 0
    ORDER BY date, category, route, status_code
    ON CONFLICT (date, category, route, status_code) DO UPDATE SET
        failed_requests = f.failed_requests + EXCLUDED.failed_requests,
        updated_at = EXCLUDED.updated_at
)
INSERT INTO "LiteLLM_DailyGatewayRequests" AS r
    (date, category, route, successful_requests, failed_requests, updated_at)
SELECT date, category, route, SUM(successful_requests), SUM(failed_requests), NOW() AT TIME ZONE 'UTC'
FROM rows
GROUP BY date, category, route
ORDER BY date, category, route
ON CONFLICT (date, category, route) DO UPDATE SET
    successful_requests = r.successful_requests + EXCLUDED.successful_requests,
    failed_requests = r.failed_requests + EXCLUDED.failed_requests,
    updated_at = EXCLUDED.updated_at
