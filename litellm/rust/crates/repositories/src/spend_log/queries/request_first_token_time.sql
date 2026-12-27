SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        api_base,
        model_group,
        model,
        "startTime",
        request_id,
        EXTRACT(epoch FROM ("completionStartTime" - "startTime")) AS time_to_first_token
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "model_group" = $1 AND "cache_hit" != 'True'
        AND "completionStartTime" IS NOT NULL
        AND "completionStartTime" != "endTime"
        AND DATE("startTime") = DATE(($2::timestamptz AT TIME ZONE 'UTC'))
    GROUP BY
        api_base,
        model_group,
        model,
        request_id
    ORDER BY
        time_to_first_token DESC
) AS result
