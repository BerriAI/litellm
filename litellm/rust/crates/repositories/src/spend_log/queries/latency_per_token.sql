SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        api_base,
        model_group,
        model,
        DATE_TRUNC('day', "startTime")::DATE AS day,
        AVG(EXTRACT(epoch FROM ("endTime" - "startTime")) / NULLIF("completion_tokens", 0)) AS avg_latency_per_token
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "startTime" >= ($2::timestamptz AT TIME ZONE 'UTC') AND "startTime" <= ($3::timestamptz AT TIME ZONE 'UTC')
        AND "model_group" = $1 AND "cache_hit" != 'True'
        AND (
            CASE
                WHEN $4 != 'null' THEN "api_key" = $4
                ELSE TRUE
            END
        )
        AND (
            CASE
                WHEN $5 != 'null' THEN "end_user" = $5
                ELSE TRUE
            END
        )
    GROUP BY
        api_base,
        model_group,
        model,
        day
    HAVING
        SUM(completion_tokens) > 0
    ORDER BY
        avg_latency_per_token DESC
) AS result
