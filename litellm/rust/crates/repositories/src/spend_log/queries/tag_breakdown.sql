SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
        jsonb_array_elements_text(request_tags) AS individual_request_tag,
        COUNT(*) AS log_count,
        SUM(spend) AS total_spend
        FROM "LiteLLM_SpendLogs"
WHERE ($1::boolean OR "user" = $2::text OR team_id = ANY($3::text[]))
  AND ($4::timestamptz IS NULL OR "startTime" >= ($4 AT TIME ZONE 'UTC'))
  AND ($5::timestamptz IS NULL OR "startTime" < (($5 + INTERVAL '1 day') AT TIME ZONE 'UTC'))
        GROUP BY individual_request_tag
) AS result
