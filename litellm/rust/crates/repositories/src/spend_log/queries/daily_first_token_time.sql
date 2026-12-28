SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        "startTime"::date AS point,
        split_part(CASE WHEN strpos(api_base, 'https://') > 0 THEN api_base ELSE model END, '/openai/', 1) AS series,
        AVG(EXTRACT(epoch FROM ("completionStartTime" - "startTime"))) AS value
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "startTime" BETWEEN ($2::timestamptz AT TIME ZONE 'UTC') AND ($3::timestamptz AT TIME ZONE 'UTC')
        AND "model_group" = $1 AND "cache_hit" != 'True'
        AND "completionStartTime" IS NOT NULL
        AND "completionStartTime" != "endTime"
    GROUP BY point, series
) AS result
