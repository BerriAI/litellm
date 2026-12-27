SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        'route' AS kind, date, category, route,
        SUM(successful_requests)::bigint AS successful_requests,
        SUM(failed_requests)::bigint AS failed_requests,
        NULL::integer AS status_code
    FROM "LiteLLM_DailyGatewayRequests"
    WHERE date >= $1 AND date <= $2
    GROUP BY date, category, route
    UNION ALL
    SELECT
        'status' AS kind, NULL, NULL, NULL,
        0::bigint,
        SUM(failed_requests)::bigint,
        status_code
    FROM "LiteLLM_DailyGatewayFailedRequests"
    WHERE date >= $1 AND date <= $2
    GROUP BY status_code
) AS result
