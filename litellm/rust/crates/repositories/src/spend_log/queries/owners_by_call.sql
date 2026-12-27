SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT "user", team_id
FROM "LiteLLM_SpendLogs"
WHERE litellm_call_id = $1::text
  AND ($2::timestamptz IS NULL OR "startTime" >= ($2 AT TIME ZONE 'UTC'))
  AND ($3::timestamptz IS NULL OR "startTime" <= ($3 AT TIME ZONE 'UTC'))
) AS result
