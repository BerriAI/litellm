SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT jsonb_build_object('spend', SUM(spend)) AS "_sum"
    FROM "LiteLLM_SpendLogs"
    WHERE "api_key" = $1 AND "startTime" >= ($2::timestamptz AT TIME ZONE 'UTC')
    GROUP BY "api_key"
) AS result
