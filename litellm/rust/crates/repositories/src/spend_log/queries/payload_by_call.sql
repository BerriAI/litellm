SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT request_id, messages, response, proxy_server_request, metadata, "user", team_id
FROM "LiteLLM_SpendLogs"
WHERE litellm_call_id = $1::text
  AND ($2::timestamptz IS NULL OR "startTime" >= ($2 AT TIME ZONE 'UTC'))
  AND ($3::timestamptz IS NULL OR "startTime" <= ($3 AT TIME ZONE 'UTC'))
  AND ($4::boolean OR "user" = $5::text OR team_id = ANY($6::text[]))
LIMIT 1
) AS result
