SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        api_base,
        model_group,
        model,
        DATE_TRUNC('day', "startTime")::DATE AS day,
        AVG(EXTRACT(epoch FROM ("completionStartTime" - "startTime"))) AS time_to_first_token
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "startTime" BETWEEN ($2::timestamptz AT TIME ZONE 'UTC') AND ($3::timestamptz AT TIME ZONE 'UTC')
        AND "model_group" = $1 AND "cache_hit" != 'True'
        AND "completionStartTime" IS NOT NULL
        AND "completionStartTime" != "endTime"
    GROUP BY
        api_base,
        model_group,
        model,
        day
    ORDER BY
        time_to_first_token DESC
) AS result
