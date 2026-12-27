SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    api_base,
    date_trunc('day', "startTime")::date AS date,
    COUNT(*) AS num_rate_limit_exceptions
FROM
    "LiteLLM_ErrorLogs"
WHERE
    "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND "startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
    AND model_group = $3
    AND status_code = '429'
GROUP BY
    api_base,
    date_trunc('day', "startTime")
ORDER BY
    date
) AS result
