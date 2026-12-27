SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT request_id, messages, response, proxy_server_request, metadata, "user", team_id
FROM "LiteLLM_SpendLogs"
WHERE request_id = $1::text
  AND ($2::boolean OR "user" = $3::text OR team_id = ANY($4::text[]))
LIMIT 1
) AS result
