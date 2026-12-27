SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT
    to_char(date_trunc('day', "startTime"), 'YYYY-MM-DD') AS day,
    api_key,
    "user",
    model,
    SUM(spend) AS spend
FROM "LiteLLM_SpendLogs"
WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC') AND "startTime" <= ($2::timestamptz AT TIME ZONE 'UTC')
AND ($3::text IS NULL OR api_key = $3)
  AND ($4::text IS NULL OR request_id = $4)
  AND ($5::text IS NULL OR "user" = $5)
  AND ($6::text[] IS NULL OR organization_id = ANY($6))
GROUP BY 1, 2, 3, 4
ORDER BY 1
) AS result
