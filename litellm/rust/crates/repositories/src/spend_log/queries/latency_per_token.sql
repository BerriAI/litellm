SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        "startTime"::date AS point,
        split_part(CASE WHEN strpos(api_base, 'https://') > 0 THEN api_base ELSE model END, '/openai/', 1) AS series,
        AVG(EXTRACT(epoch FROM ("endTime" - "startTime")) / NULLIF("completion_tokens", 0)) AS value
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
    GROUP BY point, series
    HAVING SUM(completion_tokens) > 0
) AS result
