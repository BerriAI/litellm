SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH cte AS (
        SELECT
            CASE WHEN api_base = '' THEN litellm_model_name ELSE CONCAT(litellm_model_name, '-', api_base) END AS combined_model_api_base,
            exception_type,
            COUNT(*) AS occurrences
        FROM "LiteLLM_ErrorLogs"
        WHERE
            "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
            AND "endTime" <= ($2::timestamptz AT TIME ZONE 'UTC')
            AND model_group = $3
        GROUP BY combined_model_api_base, exception_type
    )
    SELECT
        combined_model_api_base,
        SUM(occurrences) AS total_exceptions,
        json_object_agg(exception_type, occurrences) AS exception_counts
    FROM cte
    GROUP BY combined_model_api_base
    ORDER BY total_exceptions DESC
    LIMIT 200
) AS result
