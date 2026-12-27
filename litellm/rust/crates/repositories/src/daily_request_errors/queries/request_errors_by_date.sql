SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT date, NULL::integer AS status_code,
        SUM(successful_requests)::bigint AS successful_requests,
        SUM(failed_requests)::bigint AS failed_requests
    FROM "LiteLLM_DailyGatewayRequests"
    WHERE date >= $1 AND date <= $2
    GROUP BY date
    UNION ALL
    SELECT date, status_code, 0::bigint, SUM(failed_requests)::bigint
    FROM "LiteLLM_DailyGatewayFailedRequests"
    WHERE date >= $1 AND date <= $2
    GROUP BY date, status_code
) AS result
