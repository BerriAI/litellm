SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        request_id AS point,
        split_part(CASE WHEN strpos(api_base, 'https://') > 0 THEN api_base ELSE model END, '/openai/', 1) AS series,
        EXTRACT(epoch FROM ("completionStartTime" - "startTime")) AS value
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "model_group" = $1 AND "cache_hit" != 'True'
        AND "completionStartTime" IS NOT NULL
        AND "completionStartTime" != "endTime"
        AND "startTime" >= ($2::timestamptz AT TIME ZONE 'UTC')::date
        AND "startTime" < ($2::timestamptz AT TIME ZONE 'UTC')::date + 1
) AS result
