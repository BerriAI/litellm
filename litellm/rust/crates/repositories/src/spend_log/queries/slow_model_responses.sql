SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT
        split_part(COALESCE(api_base, ''), '/openai/', 1) AS api_base,
        COUNT(*) AS total_count,
        SUM(CASE
            WHEN ("endTime" - "startTime") >= (INTERVAL '1 SECOND' * CAST($1 AS INTEGER)) THEN 1
            ELSE 0
        END) AS slow_count
    FROM
        "LiteLLM_SpendLogs"
    WHERE
        "model_group" = $2
        AND "cache_hit" != 'True'
        AND "startTime" >= ($3::timestamptz AT TIME ZONE 'UTC')
        AND "startTime" <= ($4::timestamptz AT TIME ZONE 'UTC')
        AND (
            CASE
                WHEN $5 != 'null' THEN "api_key" = $5
                ELSE TRUE
            END
        )
        AND (
            CASE
                WHEN $6 != 'null' THEN "end_user" = $6
                ELSE TRUE
            END
        )
    GROUP BY 1
    ORDER BY
        slow_count DESC
) AS result
